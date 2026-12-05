"""
Clasificador visual de tipo de piel (dry / normal / oily), version 2 para el
Proyecto Final. Mismo patron de transfer learning + fine-tuning sobre
ResNet50 que en el Avance 2 (ver clasificador_imagen.py), pero con los dos
cambios que pidio el profesor en la retroalimentacion del Avance 2:

  1. Entrenar con el DATASET COMPLETO (2,756 imagenes de train), no con la
     submuestra de 220 por clase que se uso antes por restriccion de computo.
  2. Mas epocas en ambas fases, con EarlyStopping real (no se fuerza un
     numero fijo: se detiene solo si deja de mejorar, y siempre se usan los
     mejores pesos vistos, nunca los ultimos).

Ademas se agrega lo que tambien pidio el profesor: un UMBRAL DE CONFIANZA.
Si la probabilidad maxima del softmax para una imagen cae por debajo de
UMBRAL_CONFIANZA, la prediccion se marca como "incierta" y el agente (en
agente.py) debe pedir confirmacion al usuario en vez de actuar directo sobre
esa prediccion.

Pesos ImageNet: igual que en el Avance 2, se cargan desde una copia local
convertida del release antiguo de GitHub (ver convertir_pesos_resnet50.py en
../../pretrained/), porque storage.googleapis.com (host oficial de Keras)
esta bloqueado en este entorno de desarrollo.
"""
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# TIMING_TEST=1 corre solo unos pocos pasos de cada fase para medir tiempo
# por epoca antes de lanzar el entrenamiento real completo.
TIMING_TEST = os.environ.get("TIMING_TEST") == "1"

DATA_DIR = Path("/home/claude/final_proyecto/dataset_rostro_recortado")  # EXPERIMENTO: recorte de rostro
WORK_DIR = Path("/home/claude/final_proyecto/repo")
GRAF_DIR = WORK_DIR / "graficas"
DATOS_DIR = WORK_DIR / "datos"
MODEL_DIR = WORK_DIR / "modelos"
for d in (GRAF_DIR, DATOS_DIR, MODEL_DIR):
    d.mkdir(exist_ok=True, parents=True)

CLASSES = ["dry", "normal", "oily"]
IMG_SIZE = 96
BATCH = 32
EPOCHS_FASE1 = 30
EPOCHS_FASE2 = 15
UMBRAL_CONFIANZA = 0.60
CLEAN_WEIGHTS = "/home/claude/final_proyecto/pretrained/resnet50_imagenet_notop_clean.weights.h5"

# --- Ajustes tras el primer intento con el dataset completo ---
# El primer entrenamiento con el dataset completo dio PEOR resultado que la
# submuestra del Avance 2 (32.8% vs 41.0% de accuracy en prueba). Revisando
# el log: (a) train accuracy solo llego a ~0.52, es decir el modelo se
# quedo corto de ajustar (underfitting), no sobre-ajustado; (b) con el
# desbalance real de clases (652/1104/1000, ~1.7x) el class_weight
# "balanced" sobre-corrige mas de lo que ayuda, cosa que no se notaba antes
# porque la submuestra del Avance 2 ya tenia las 3 clases parejas (220 cada
# una) y ahi el class_weight no hacia casi nada. Con underfitting, mas
# dropout tampoco ayuda. Se ajustan los 3 puntos a la vez, cada uno con su
# propia justificacion, no por prueba y error ciego:
USAR_CLASS_WEIGHT = False   # no estaba disponible/relevante en el Avance 2; aqui sobre-corrige
DROPOUT = 0.25              # antes 0.4; el modelo esta underfit, no overfit
PATIENCE_FASE1 = 9          # antes 6; dejar converger mas antes de detener
PATIENCE_FASE2 = 7          # antes 4


def main():
    t_inicio = time.time()

    train_ds_raw = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "train", labels="inferred", label_mode="int", class_names=CLASSES,
        image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH, shuffle=True, seed=SEED,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "valid", labels="inferred", label_mode="int", class_names=CLASSES,
        image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH, shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "test", labels="inferred", label_mode="int", class_names=CLASSES,
        image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH, shuffle=False,
    )

    conteos_train = {c: len(list((DATA_DIR / "train" / c).glob("*.jpg"))) for c in CLASSES}
    print("Entrenando con el dataset COMPLETO (sin submuestreo):")
    for c, n in conteos_train.items():
        print(f"  {c}: {n} imagenes")
    print(f"  total train: {sum(conteos_train.values())}")

    AUTOTUNE = tf.data.AUTOTUNE
    val_ds_eval = val_ds  # version sin shuffle para evaluar en el mismo orden
    train_ds = train_ds_raw.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    test_ds = test_ds.prefetch(AUTOTUNE)

    class_weight = None
    if USAR_CLASS_WEIGHT:
        train_labels = []
        for i, c in enumerate(CLASSES):
            train_labels += [i] * conteos_train[c]
        cw = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=train_labels)
        class_weight = {i: w for i, w in enumerate(cw)}
    print("class_weight:", class_weight, "(desactivado: el desbalance es leve, ~1.7x, y sobre-corregia)" if class_weight is None else "")

    if TIMING_TEST:
        train_ds = train_ds.take(5)
        val_ds = val_ds.take(3)
        print(">>> MODO TIMING_TEST: solo unos pocos batches, solo para medir tiempo <<<")

    # Aumento de datos SOLO geometrico: el color/brillo es la senal diagnostica
    # del tipo de piel (grasa = brillo/reflejos, seca = tono mate), asi que no
    # se usa jitter de color ni flip vertical (alteraria rasgos anatomicos).
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.06),
        tf.keras.layers.RandomZoom(0.08),
    ], name="aumento_datos")

    from tensorflow.keras.applications.resnet50 import preprocess_input

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = data_augmentation(inputs)
    x = tf.keras.layers.Lambda(preprocess_input)(x)
    base_model = tf.keras.applications.ResNet50(weights=None, include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base_model.load_weights(CLEAN_WEIGHTS)
    base_model.trainable = False
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(DROPOUT)(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="clasificador_tipo_piel_v3_rostro")

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    epocas_f1 = 1 if TIMING_TEST else EPOCHS_FASE1
    epocas_f2 = 1 if TIMING_TEST else EPOCHS_FASE2

    print(f"\n=== FASE 1: entrenamiento con base ResNet50 congelada (hasta {epocas_f1} epocas) ===")
    t0 = time.time()
    hist1 = model.fit(
        train_ds, validation_data=val_ds, epochs=epocas_f1, class_weight=class_weight,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE_FASE1, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
        ], verbose=2,
    )
    print(f"[tiempo fase 1: {time.time()-t0:.1f}s, {len(hist1.history['loss'])} epocas corridas]")

    # EarlyStopping(restore_best_weights=True) de FASE 2 solo compara entre
    # los epocas DENTRO de esa misma llamada a fit(); no sabe que tan buena
    # era la fase 1 al terminar. En las dos corridas que se hicieron de
    # este script, la fase 2 arranco empeorando el val_loss desde el primer
    # epoch y nunca volvio a alcanzar el punto donde la fase 1 se habia
    # quedado (fine-tuning de mas capas desestabiliza mas de lo que afina,
    # con este tamanio de dataset). Por eso aqui se guarda explicitamente
    # el estado al final de la fase 1 y, despues de la fase 2, se evalua
    # val_loss de las DOS fases y se conserva la que de verdad generalice
    # mejor, en vez de asumir que el fine-tuning siempre ayuda.
    pesos_fin_fase1 = model.get_weights()
    val_loss_fase1 = model.evaluate(val_ds, verbose=0)[0]
    print(f"[val_loss al final de fase 1: {val_loss_fase1:.4f}]")

    print(f"\n=== FASE 2: fine-tuning (ultimas 15 capas del base descongeladas, lr bajo, hasta {epocas_f2} epocas) ===")
    base_model.trainable = True
    for layer in base_model.layers[:-15]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    hist2 = model.fit(
        train_ds, validation_data=val_ds, epochs=epocas_f2, class_weight=class_weight,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE_FASE2, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
        ], verbose=2,
    )
    print(f"[tiempo fase 2: {time.time()-t0:.1f}s, {len(hist2.history['loss'])} epocas corridas]")

    val_loss_fase2 = model.evaluate(val_ds, verbose=0)[0]
    print(f"[val_loss al final de fase 2 (su mejor epoca ya restaurada): {val_loss_fase2:.4f}]")
    if val_loss_fase1 <= val_loss_fase2:
        print(f"-> Se conserva el modelo de FASE 1 ({val_loss_fase1:.4f} <= {val_loss_fase2:.4f}): "
              "el fine-tuning no mejoro la generalizacion en esta corrida.")
        model.set_weights(pesos_fin_fase1)
    else:
        print(f"-> Se conserva el modelo de FASE 2 ({val_loss_fase2:.4f} < {val_loss_fase1:.4f}): "
              "el fine-tuning si mejoro la generalizacion.")

    if TIMING_TEST:
        print(f"\n[TIMING_TEST total: {time.time()-t_inicio:.1f}s]")
        return

    model.save(MODEL_DIR / "clasificador_imagen_resnet50_v3_rostro.keras")
    print("Modelo guardado.")

    for nombre, ds in [("validacion", val_ds_eval), ("prueba", test_ds)]:
        y_true = np.concatenate([y.numpy() for _, y in ds])
        y_prob = model.predict(ds, verbose=0)
        y_pred = y_prob.argmax(axis=1)
        confianza = y_prob.max(axis=1)
        print(f"\n--- Reporte en conjunto de {nombre} ---")
        report = classification_report(y_true, y_pred, target_names=CLASSES, digits=3)
        print(report)

        if nombre == "prueba":
            with open(DATOS_DIR / "reporte_clasificador_imagen_v3_rostro.txt", "w") as f:
                f.write(report)
            cm = confusion_matrix(y_true, y_pred)
            plt.figure(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt="d", xticklabels=CLASSES, yticklabels=CLASSES, cmap="Blues")
            plt.xlabel("Prediccion"); plt.ylabel("Real")
            plt.title("Matriz de confusion, clasificador v3 (prueba, con recorte de rostro)")
            plt.tight_layout()
            plt.savefig(GRAF_DIR / "matriz_confusion_imagen_v3_rostro.png", dpi=150)
            plt.close()

            prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro")
            acc = float((y_true == y_pred).mean())

            # --- analisis del umbral de confianza ---
            seguras = confianza >= UMBRAL_CONFIANZA
            n_seguras = int(seguras.sum())
            n_inciertas = int((~seguras).sum())
            acc_seguras = float((y_true[seguras] == y_pred[seguras]).mean()) if n_seguras else float("nan")
            acc_inciertas = float((y_true[~seguras] == y_pred[~seguras]).mean()) if n_inciertas else float("nan")

            print(f"\n--- Umbral de confianza = {UMBRAL_CONFIANZA} ---")
            print(f"Predicciones seguras (confianza >= umbral): {n_seguras}/{len(y_true)} "
                  f"({100*n_seguras/len(y_true):.1f}%), accuracy entre ellas: {acc_seguras:.3f}")
            print(f"Predicciones inciertas (confianza < umbral, se pediria confirmacion): "
                  f"{n_inciertas}/{len(y_true)} ({100*n_inciertas/len(y_true):.1f}%), "
                  f"accuracy entre ellas si se aceptaran sin confirmar: {acc_inciertas:.3f}")

            pd.DataFrame([{
                "modelo": "ResNet50 transfer learning + fine-tuning (v3, dataset completo + recorte de rostro)",
                "accuracy": acc, "precision_macro": prec, "recall_macro": rec, "f1_macro": f1,
                "umbral_confianza": UMBRAL_CONFIANZA,
                "pct_predicciones_seguras": 100 * n_seguras / len(y_true),
                "accuracy_predicciones_seguras": acc_seguras,
                "pct_predicciones_inciertas": 100 * n_inciertas / len(y_true),
                "accuracy_predicciones_inciertas_sin_confirmar": acc_inciertas,
                "n_train_imagenes": sum(conteos_train.values()),
            }]).to_csv(DATOS_DIR / "metricas_clasificador_imagen_v3_rostro.csv", index=False)

            # histograma de confianza, para mostrar donde cae el umbral
            plt.figure(figsize=(6, 4))
            plt.hist(confianza[y_true == y_pred], bins=20, alpha=0.6, label="predicciones correctas")
            plt.hist(confianza[y_true != y_pred], bins=20, alpha=0.6, label="predicciones incorrectas")
            plt.axvline(UMBRAL_CONFIANZA, color="red", linestyle="--", label=f"umbral = {UMBRAL_CONFIANZA}")
            plt.xlabel("Confianza del modelo (probabilidad maxima)"); plt.ylabel("Cantidad de imagenes")
            plt.title("Distribucion de confianza, conjunto de prueba")
            plt.legend(); plt.tight_layout()
            plt.savefig(GRAF_DIR / "histograma_confianza_imagen_v3_rostro.png", dpi=150)
            plt.close()

    def plot_hist(h1, h2, key, fname, ylabel):
        v1 = h1.history.get(key, [])
        v2 = h2.history.get(key, [])
        plt.figure(figsize=(6, 4))
        plt.plot(range(1, len(v1) + 1), v1, label="fase 1 (base congelada)")
        if v2:
            plt.plot(range(len(v1) + 1, len(v1) + len(v2) + 1), v2, label="fase 2 (fine-tuning)")
            plt.axvline(len(v1) + 0.5, color="gray", linestyle="--", alpha=0.5)
        plt.xlabel("epoca"); plt.ylabel(ylabel); plt.legend(); plt.tight_layout()
        plt.savefig(GRAF_DIR / fname, dpi=150)
        plt.close()

    plot_hist(hist1, hist2, "val_accuracy", "curva_val_accuracy_imagen_v3_rostro.png", "Accuracy de validacion")
    plot_hist(hist1, hist2, "val_loss", "curva_val_loss_imagen_v3_rostro.png", "Loss de validacion")
    print(f"\nListo. Tiempo total: {time.time()-t_inicio:.1f}s")


if __name__ == "__main__":
    main()
