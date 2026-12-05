"""
analizar_umbral.py

Analisis adicional (Tema 10.1: "el umbral cambia las metricas") sobre el
clasificador de imagen YA ENTRENADO: en vez de mirar un solo umbral de
confianza (0.60), se barren varios valores para ver el intercambio real
entre cuantas predicciones se aceptan directo y que tan confiables son.
No vuelve a entrenar nada, solo carga el modelo guardado y corre
inferencia sobre el conjunto de prueba.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

DATA_DIR = Path("/home/claude/final_proyecto/dataset_raw/Oily-Dry-Skin-Types")
MODEL_PATH = Path("/home/claude/final_proyecto/repo/modelos/clasificador_imagen_resnet50_v2.keras")
OUT_CSV = Path("/home/claude/final_proyecto/repo/datos/barrido_umbral_confianza.csv")

CLASSES = ["dry", "normal", "oily"]
IMG_SIZE = 96
UMBRALES = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]


def main():
    modelo = tf.keras.models.load_model(MODEL_PATH, custom_objects={"preprocess_input": preprocess_input})

    test_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "test", labels="inferred", label_mode="int", class_names=CLASSES,
        image_size=(IMG_SIZE, IMG_SIZE), batch_size=32, shuffle=False,
    )
    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    y_prob = modelo.predict(test_ds, verbose=0)
    y_pred = y_prob.argmax(axis=1)
    confianza = y_prob.max(axis=1)
    n_total = len(y_true)

    filas = []
    for u in UMBRALES:
        seguras = confianza >= u
        n_seguras = int(seguras.sum())
        acc_seguras = float((y_true[seguras] == y_pred[seguras]).mean()) if n_seguras else float("nan")
        filas.append({
            "umbral": u,
            "pct_cubierto": 100 * n_seguras / n_total,
            "n_predicciones_directas": n_seguras,
            "accuracy_predicciones_directas": acc_seguras,
            "pct_pide_confirmacion": 100 * (n_total - n_seguras) / n_total,
        })

    df = pd.DataFrame(filas)
    df.to_csv(OUT_CSV, index=False)
    print(df.to_string(index=False))
    print(f"\nGuardado en {OUT_CSV}")


if __name__ == "__main__":
    main()
