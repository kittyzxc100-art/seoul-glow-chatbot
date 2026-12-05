"""
clasificador_texto.py

Representacion del texto (TF-IDF) y clasificador de intenciones
conversacionales para el asistente de Seoul Glow (Avance de proyecto 2).

Entrena y compara dos clasificadores sobre la misma representacion TF-IDF
(Naive Bayes y SVM lineal), igual que en clase se comparan distintas
configuraciones sobre el mismo conjunto de caracteristicas, y se queda con
el mejor para el resto del proyecto.
"""

import os

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, precision_recall_fscore_support,
)

from preprocesamiento import preprocesar

SEED = 42
np.random.seed(SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATOS_DIR = os.path.join(BASE_DIR, "datos")
GRAFICAS_DIR = os.path.join(BASE_DIR, "graficas")
MODELOS_DIR = os.path.join(BASE_DIR, "modelos")


def cargar_dataset():
    ruta = os.path.join(DATOS_DIR, "dataset_intenciones.csv")
    df = pd.read_csv(ruta)
    return df


def main():
    os.makedirs(GRAFICAS_DIR, exist_ok=True)
    df = cargar_dataset()
    print(f"Dataset cargado: {len(df)} mensajes, {df['intencion'].nunique()} intenciones\n")

    # --- Preprocesamiento (tokenizacion + normalizacion + stopwords + stemming) ---
    df["texto_procesado"] = df["texto"].apply(preprocesar)
    print("Ejemplo de preprocesamiento:")
    print(df[["texto", "texto_procesado"]].head(3).to_string(index=False))
    print()

    # --- Division entrenamiento / prueba (estratificada, igual que en clase) ---
    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        df["texto_procesado"], df["intencion"],
        test_size=0.25, stratify=df["intencion"], random_state=SEED,
    )
    print(f"Entrenamiento: {len(X_train_txt)}  |  Prueba: {len(X_test_txt)}\n")

    # --- Representacion TF-IDF (se ajusta SOLO con entrenamiento, para no
    #     filtrar informacion de prueba hacia el vectorizador) ---
    vectorizador = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X_train = vectorizador.fit_transform(X_train_txt)
    X_test = vectorizador.transform(X_test_txt)
    print(f"Vocabulario TF-IDF: {len(vectorizador.vocabulary_)} terminos")
    print(f"Matriz de entrenamiento: {X_train.shape}\n")

    # --- Entrenar y comparar dos clasificadores sobre la misma representacion ---
    modelos = {
        "Naive Bayes": MultinomialNB(),
        "SVM (kernel lineal)": SVC(kernel="linear", C=1.0, probability=True, random_state=SEED),
    }

    resultados = {}
    reportes_texto = {}
    predicciones = {}

    for nombre, modelo in modelos.items():
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        p, r, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
        resultados[nombre] = {"accuracy": acc, "precision_macro": p, "recall_macro": r, "f1_macro": f1}
        predicciones[nombre] = y_pred
        reportes_texto[nombre] = classification_report(y_test, y_pred, zero_division=0, digits=3)

        print("=" * 70)
        print(nombre)
        print("=" * 70)
        print(reportes_texto[nombre])

    tabla = pd.DataFrame(resultados).T.sort_values("accuracy", ascending=False)
    print("\nComparacion de modelos:")
    print(tabla.round(4).to_string())

    mejor_nombre = tabla.index[0]
    print(f"\nMejor modelo: {mejor_nombre} (accuracy = {resultados[mejor_nombre]['accuracy']:.4f})")

    # --- Grafica de comparacion ---
    plt.figure(figsize=(7, 4.5))
    barras = plt.bar(resultados.keys(), [r["accuracy"] for r in resultados.values()],
                      color=["#c9184a", "#800f2f"])
    for b, v in zip(barras, [r["accuracy"] for r in resultados.values()]):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center")
    plt.ylim(0, 1.05)
    plt.ylabel("Accuracy en prueba")
    plt.title("Clasificador de intenciones: Naive Bayes vs SVM (sobre TF-IDF)")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFICAS_DIR, "comparacion_texto.png"), dpi=150)
    plt.close()

    # --- Matriz de confusion del mejor modelo ---
    y_best = predicciones[mejor_nombre]
    etiquetas = sorted(df["intencion"].unique())
    cm = confusion_matrix(y_test, y_best, labels=etiquetas)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=etiquetas).plot(
        ax=ax, cmap="RdPu", colorbar=False, xticks_rotation=45)
    ax.set_title(f"Matriz de confusion - {mejor_nombre}")
    plt.tight_layout()
    plt.savefig(os.path.join(GRAFICAS_DIR, "matriz_confusion_texto.png"), dpi=150)
    plt.close()

    # --- Guardar resultados a CSV (evidencia) ---
    out = pd.DataFrame({
        "texto": X_test_txt.values,
        "intencion_real": y_test.values,
        "intencion_predicha_nb": predicciones["Naive Bayes"],
        "intencion_predicha_svm": predicciones["SVM (kernel lineal)"],
    })
    out["correcto_mejor_modelo"] = (out[f"intencion_predicha_{'nb' if mejor_nombre=='Naive Bayes' else 'svm'}"] == out["intencion_real"])
    out.to_csv(os.path.join(DATOS_DIR, "resultados_clasificador_texto.csv"), index=False, encoding="utf-8-sig")
    tabla.round(4).to_csv(os.path.join(DATOS_DIR, "metricas_clasificador_texto.csv"), encoding="utf-8-sig")

    # --- Casos con error del mejor modelo (para el analisis de limitaciones) ---
    errores = out[~out["correcto_mejor_modelo"]]
    print(f"\nCasos mal clasificados por el mejor modelo ({len(errores)}):")
    if len(errores):
        print(errores[["texto", "intencion_real"]].to_string(index=False))
    else:
        print("Ninguno en este lote de prueba.")

    # --- Reentrenar el modelo elegido (SVM) con TODO el dataset etiquetado ---
    # Los numeros reportados arriba (accuracy, matriz de confusion, etc.) son
    # la evaluacion honesta sobre el 25% que el modelo nunca vio durante el
    # entrenamiento. Para el chatbot real conviene aprovechar el 100% de los
    # ejemplos disponibles, asi que el modelo que se guarda para produccion
    # se reentrena sobre todo el dataset una vez ya elegido el ganador.
    os.makedirs(MODELOS_DIR, exist_ok=True)
    X_todo_txt = df["texto_procesado"]
    y_todo = df["intencion"]
    vectorizador_final = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X_todo = vectorizador_final.fit_transform(X_todo_txt)
    modelo_final = SVC(kernel="linear", C=1.0, probability=True, random_state=SEED)
    modelo_final.fit(X_todo, y_todo)
    joblib.dump(vectorizador_final, os.path.join(MODELOS_DIR, "vectorizador_tfidf.joblib"))
    joblib.dump(modelo_final, os.path.join(MODELOS_DIR, "clasificador_intencion_svm.joblib"))
    print(f"\nModelo final (SVM, reentrenado con los {len(df)} ejemplos) guardado en {MODELOS_DIR}/")

    return {
        "vectorizador": vectorizador,
        "modelos": modelos,
        "mejor_nombre": mejor_nombre,
        "tabla": tabla,
    }


if __name__ == "__main__":
    main()
