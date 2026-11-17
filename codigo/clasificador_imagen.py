"""
Clasificador visual de tipo de piel (dry / normal / oily) con transfer
learning sobre ResNet50 preentrenado en ImageNet, siguiendo el patron de
Clase5_Tema9_CNN_Clasificacion.ipynb: aumento de datos como capas de Keras,
base congelada en una primera fase, luego fine-tuning de las ultimas capas
con tasa de aprendizaje baja.

Dataset: "Oily, Dry and Normal Skin Types Dataset" (Kaggle), descargado por
la alumna y ya dividido en train/valid/test por el proveedor del dataset.
Los pesos ImageNet se cargan desde una copia local verificada (ver
convertir_pesos_resnet50.py) porque storage.googleapis.com, host oficial de
Keras, esta bloqueado en este entorno de desarrollo.
"""
import os
import random
import shutil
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

QUICK_TEST = os.environ.get("QUICK_TEST") == "1"

DATA_DIR = Path("/home/claude/proyecto2/imagenes_raw/Oily-Dry-Skin-Types")
WORK_DIR = Path("/home/claude/proyecto2/repo")
GRAF_DIR = WORK_DIR / "graficas"
DATOS_DIR = WORK_DIR / "datos"
MODEL_DIR = WORK_DIR / "modelos"
for d in (GRAF_DIR, DATOS_DIR, MODEL_DIR):
    d.mkdir(exist_ok=True)

CLASSES = ["dry", "normal", "oily"]
IMG_SIZE = 96
BATCH = 32
TRAIN_PER_CLASS = 20 if QUICK_TEST else 220
EPOCHS_FASE1 = 1 if QUICK_TEST else 14
EPOCHS_FASE2 = 1 if QUICK_TEST else 7
CLEAN_WEIGHTS = "/home/claude/proyecto2/pretrained/resnet50_imagenet_notop_clean.weights.h5"

SUBSET_DIR = Path("/home/claude/proyecto2/train_subset")


def construir_subset_train():
    if SUBSET_DIR.exists():
        shutil.rmtree(SUBSET_DIR)
    rng = random.Random(SEED)
    conteos = {}
    for c in CLASSES:
        src = DATA_DIR / "train" / c
        dst = SUBSET_DIR / c
        dst.mkdir(parents=True)
        files = sorted(src.glob("*.jpg"))
        rng.shuffle(files)
        chosen = files[:TRAIN_PER_CLASS]
        for fp in chosen:
            (dst / fp.name).symlink_to(fp)
        conteos[c] = (len(chosen), len(files))
    return conteos


def main():
    conteos = construir_subset_train()
    print("Submuestra de entrenamiento (balanceada por restriccion de computo, solo CPU):")
    for c, (n, total) in conteos.items():
        print(f"  {c}: {n} de {total} disponibles")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        SUBSET_DIR, labels="inferred", label_mode="int", class_names=CLASSES,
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

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds_eval = val_ds  # se reutiliza tal cual para evaluar, sin shuffle
    val_ds = val_ds.prefetch(AUTOTUNE)
    test_ds = test_ds.prefetch(AUTOTUNE)

    train_labels = []
    for i, c in enumerate(CLASSES):
        train_labels += [i] * conteos[c][0]
    cw = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=train_labels)
    class_weight = {i: w for i, w in enumerate(cw)}
    print("class_weight:", class_weight)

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
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="clasificador_tipo_piel")

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    print("\n=== FASE 1: entrenamiento con base ResNet50 congelada ===")
    hist1 = model.fit(
        train_ds, validation_data=val_ds, epochs=EPOCHS_FASE1, class_weight=class_weight,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        ], verbose=2,
    )

    print("\n=== FASE 2: fine-tuning (ultimas 15 capas del base descongeladas, lr bajo) ===")
    base_model.trainable = True
    for layer in base_model.layers[:-15]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    hist2 = model.fit(
        train_ds, validation_data=val_ds, epochs=EPOCHS_FASE2, class_weight=class_weight,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
        ], verbose=2,
    )

    model.save(MODEL_DIR / "clasificador_imagen_resnet50.keras")
    print("Modelo guardado.")

    for nombre, ds in [("validacion", val_ds_eval), ("prueba", test_ds)]:
        y_true = np.concatenate([y.numpy() for _, y in ds])
        y_prob = model.predict(ds, verbose=0)
        y_pred = y_prob.argmax(axis=1)
        print(f"\n--- Reporte en conjunto de {nombre} ---")
        report = classification_report(y_true, y_pred, target_names=CLASSES, digits=3)
        print(report)
        if nombre == "prueba":
            with open(DATOS_DIR / "reporte_clasificador_imagen.txt", "w") as f:
                f.write(report)
            cm = confusion_matrix(y_true, y_pred)
            plt.figure(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt="d", xticklabels=CLASSES, yticklabels=CLASSES, cmap="Blues")
            plt.xlabel("Prediccion"); plt.ylabel("Real")
            plt.title("Matriz de confusion, clasificador de imagen (prueba)")
            plt.tight_layout()
            plt.savefig(GRAF_DIR / "matriz_confusion_imagen.png", dpi=150)
            plt.close()

            prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro")
            acc = float((y_true == y_pred).mean())
            pd.DataFrame([{
                "modelo": "ResNet50 transfer learning + fine-tuning",
                "accuracy": acc, "precision_macro": prec, "recall_macro": rec, "f1_macro": f1,
            }]).to_csv(DATOS_DIR / "metricas_clasificador_imagen.csv", index=False)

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

    plot_hist(hist1, hist2, "val_accuracy", "curva_val_accuracy_imagen.png", "Accuracy de validacion")
    plot_hist(hist1, hist2, "val_loss", "curva_val_loss_imagen.png", "Loss de validacion")
    print("\nListo.")


if __name__ == "__main__":
    main()
