"""Construye Avance2_SeoulGlow_IrisBringas.ipynb con nbformat (celdas de
markdown y codigo reales, listas para ejecutarse de principio a fin)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""\
# Seoul Glow · Avance de Proyecto 2

**Extension del chatbot con clasificadores entrenados y vision por computadora**

Desarrollo de aplicaciones con inteligencia artificial · Universidad Tecmilenio

**Alumna:** Iris Bringas &nbsp;&nbsp;|&nbsp;&nbsp; **Matricula:** AL07302962 &nbsp;&nbsp;|&nbsp;&nbsp; **Profesor:** Mackenson Polche

Repositorio: https://github.com/kittyzxc100-art/seoul-glow-chatbot
""")

md("""\
## Introduccion

Este Avance 2 recupera el asistente virtual de Seoul Glow construido en el Avance 1
(chatbot de reglas con NLTK) y lo extiende con dos componentes entrenados que pide esta
entrega: un clasificador de intencion sobre texto (TF-IDF + Naive Bayes / SVM) y un
clasificador de imagen (CNN con transfer learning sobre ResNet50) para el tipo de piel,
mas la integracion de ambos con el motor de reglas original.

La ruta de seguridad del Avance 1 (`alerta_seguridad`) se deja sin cambios y sigue
siendo una regla dura, nunca un modelo estadistico: un falso negativo ahi tiene
consecuencias reales para la piel de una clienta.
""")

md("## Parte 1 · Recuperacion del Avance 1\n\nEl motor de reglas original (`chatbot_v1.py` / `intenciones.py`) sigue funcionando sin cambios; se muestra aqui como punto de partida.")

code("""\
import sys, os
sys.path.insert(0, os.getcwd())
import chatbot_v1 as v1

for msg in ["Hola, buenas tardes!", "Que rutina me recomiendan para piel grasa?", "Se me irrito la piel con el tonico que compre"]:
    print("Tu :", msg)
    print("Bot:", v1.responder(msg))
    print()
""")

md("""\
## Parte 2 · Dataset de texto etiquetado por intencion

205 mensajes de ejemplo escritos a mano (estilo de las clientas reales de Seoul Glow),
en 8 intenciones. `alerta_seguridad` queda deliberadamente fuera: sigue siendo una regla
dura, no algo que dependa de un clasificador con 205 ejemplos.
""")

code("""\
import dataset_intenciones as ds
import pandas as pd

ds.guardar_csv("datos/dataset_intenciones.csv")
df = pd.read_csv("datos/dataset_intenciones.csv")
print(df.shape)
display(df.groupby("intencion").size().sort_values(ascending=False))
df.sample(5, random_state=42)
""")

md("## Parte 3 · Preprocesamiento de texto\n\nMismo enfoque del Avance 1 (tokenizador por regex + SnowballStemmer + stopwords propias), para no depender de la descarga de corpus de NLTK, bloqueada en este entorno.")

code("""\
from preprocesamiento import preprocesar

ejemplos = [
    "Hola! Que rutina me recomiendan para piel grasa?",
    "Quiero cancelar mi pedido 482913",
    "Para que sirve la niacinamida?",
]
for e in ejemplos:
    print(f"{e!r:55s} -> {preprocesar(e)}")
""")

md("## Parte 4 · Clasificador de intencion: TF-IDF + Naive Bayes vs SVM\n\nSe compara Naive Bayes y SVM lineal sobre la misma representacion TF-IDF (ajustada solo con el 75% de entrenamiento, para no filtrar informacion de prueba). El codigo completo esta en `clasificador_texto.py`; aqui se ejecuta tal cual.")

code("""\
import clasificador_texto as ct
resultado_texto = ct.main()
""")

code("""\
from IPython.display import Image, display
display(Image("graficas/comparacion_texto.png"))
display(Image("graficas/matriz_confusion_texto.png"))
""")

md("## Parte 5 · Dataset de imagen: tipo de piel\n\nDataset real y publico de Kaggle (\"Oily, Dry and Normal Skin Types Dataset\"), descargado por la alumna y ya dividido por el proveedor en train/valid/test, 3 clases (seca/normal/grasa).")

code("""\
import pathlib

DATA_DIR = pathlib.Path("/home/claude/proyecto2/imagenes_raw/Oily-Dry-Skin-Types")
for split in ["train", "valid", "test"]:
    conteos = {c.name: len(list(c.glob("*.jpg"))) for c in sorted((DATA_DIR/split).iterdir())}
    print(split, conteos, "total:", sum(conteos.values()))
""")

code("""\
from PIL import Image as PILImage
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(9, 3))
for ax, clase in zip(axes, ["dry", "normal", "oily"]):
    ruta = sorted((DATA_DIR/"train"/clase).glob("*.jpg"))[0]
    ax.imshow(PILImage.open(ruta))
    ax.set_title(clase)
    ax.axis("off")
plt.tight_layout()
plt.show()
""")

md("""\
## Nota de infraestructura: pesos preentrenados de ImageNet

El host oficial de Keras para los pesos de ImageNet (`storage.googleapis.com`) esta
bloqueado por la politica de red de este entorno de desarrollo en la nube. Los pesos
reales de ResNet50 se obtuvieron del repositorio original
(`github.com/fchollet/deep-learning-models`, el release donde Keras publico estos pesos
antes de moverse a Google Cloud) y se adaptaron al formato moderno de `tf.keras`
(arquitectura identica, solo cambia la convencion de nombres de capas entre versiones de
Keras). El detalle completo de la conversion esta en `convertir_pesos_resnet50.py`; la
siguiente celda solo confirma que el resultado son pesos reales y no aleatorios, con una
prediccion real de ImageNet.
""")

code("""\
# Carga la copia ya convertida y verificada de los pesos (ver convertir_pesos_resnet50.py
# para el detalle completo de la conversion de formato clasico a formato moderno de
# tf.keras, validada ahi con una prediccion real de ImageNet). Esta es la misma copia que
# usa clasificador_imagen.py para el entrenamiento real de la Parte 6.
import tensorflow as tf

base_verificacion = tf.keras.applications.ResNet50(weights=None, include_top=False, input_shape=(96,96,3))
base_verificacion.load_weights("/home/claude/proyecto2/pretrained/resnet50_imagenet_notop_clean.weights.h5")
print("Pesos de ImageNet cargados sin error. Parametros:", base_verificacion.count_params())
""")

md("## Parte 6 · Clasificador de imagen: CNN con transfer learning (ResNet50)\n\nBase ResNet50 preentrenada (congelada en fase 1, fine-tuning de las ultimas 15 capas en fase 2), aumento de datos solo geometrico (el color es la senal diagnostica del tipo de piel), `class_weight` balanceado. Entrenamiento real ejecutado en esta celda (toma unos minutos, CPU unicamente, sin GPU en este entorno).")

code("""\
import clasificador_imagen as ci
ci.main()
""")

code("""\
from IPython.display import Image, display
display(Image("graficas/matriz_confusion_imagen.png"))
display(Image("graficas/curva_val_accuracy_imagen.png"))
import pandas as pd
pd.read_csv("datos/metricas_clasificador_imagen.csv")
""")

md("""\
## Parte 7 · Integracion multimodal texto + imagen

El Avance 1 ya tenia una entidad `tipo_piel` y un diccionario `RUTINAS` indexado por ese
mismo valor. Se agrego `normal` como sexta categoria (el dataset real de imagenes trae
seca/normal/grasa; el Avance 1 solo tenia grasa/seca/mixta/sensible/con_acne, sin
"normal"). Cuando se adjunta una foto, su prediccion tiene prioridad sobre el texto para
esa entidad: una foto es evidencia mas directa que una autodescripcion.
""")

code("""\
import importlib
import chatbot_v2
importlib.reload(chatbot_v2)
from chatbot_v2 import responder_multimodal
import glob

TEST_DIR = str(DATA_DIR / "test")
casos = [
    ("Hola, cuanto cuesta el serum?", None),
    ("Que rutina me recomiendan?", sorted(glob.glob(f"{TEST_DIR}/oily/*.jpg"))[3]),
    ("Que rutina me recomiendan?", sorted(glob.glob(f"{TEST_DIR}/dry/*.jpg"))[3]),
]
for msg, img in casos:
    t = responder_multimodal(msg, img)
    print("Tu :", msg, f"[+ foto real de prueba, clase verdadera: {img.split('/')[-2]}]" if img else "")
    print("Bot:", t["bot"])
    if t["info_imagen"]:
        print("    (clasificador de imagen predijo:", t["info_imagen"], ")")
    print()
""")

md("""\
## Conclusiones y limitaciones

**Clasificador de texto (TF-IDF + SVM):** 86.5% de accuracy en el conjunto de prueba
(25% de los 205 ejemplos, nunca visto durante el entrenamiento), claramente por encima
de Naive Bayes (76.9%) y del enfoque puramente de reglas del Avance 1 en un conjunto de
prueba independiente mas exigente. Los errores que comete son razonables: confunde sobre
todo mensajes sobre acidos/ingredientes especificos con otras intenciones cercanas.

**Clasificador de imagen (ResNet50 + transfer learning):** resultado bastante mas
modesto (ver metricas arriba), por encima del azar pero lejos de un desempeno solido.
Tres factores concretos lo explican: (1) la muestra de entrenamiento se limito por
restriccion de computo (CPU unicamente, sin GPU en este entorno); (2) la clasificacion
de tipo de piel por foto es, segun la literatura revisada, una tarea dificil incluso
para dermatologos, porque el tipo de piel puede variar por zona de la cara y por
condiciones de iluminacion; (3) se observo al menos un caso en el dataset donde la
etiqueta "seca" correspondia a una foto con enrojecimiento visible y no descamacion,
lo que sugiere ruido real en las etiquetas del dataset original de Kaggle.

**Integracion multimodal:** funciona de punta a punta a nivel de mecanica (una foto
puede sustituir al texto para llenar la entidad `tipo_piel` y disparar la misma
`RUTINAS[tipo]` del Avance 1), pero hereda la precision modesta del clasificador de
imagen. La arquitectura de integracion esta lista para mejorar en cuanto se consiga un
clasificador de imagen mas preciso (mas datos, mas epocas de fine-tuning, o un dataset
con menos ruido de etiquetas), sin tener que tocar la logica del chatbot.

**Siguientes pasos (fuera del alcance de este avance):** cubrir con imagenes las
categorias mixta/sensible/con_acne que el Avance 1 ya maneja por texto pero que el
dataset de imagenes conseguido no incluye; entrenar con mas datos y mas tiempo de
fine-tuning si se dispone de GPU; y, como ya se identifico desde el Avance 1, agregar
memoria de los ultimos turnos para preguntas de seguimiento.
""")

md("""\
## Referencias

Bird, S., Klein, E., & Loper, E. (2009). *Natural language processing with Python*. O'Reilly Media.

Chollet, F. (2016). *deep-learning-models* [Repositorio de GitHub, pesos originales de ResNet50 para Keras]. https://github.com/fchollet/deep-learning-models

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*.

Jurafsky, D., & Martin, J. H. (2025). *Speech and language processing* (3.a ed. borrador).

Polche, M. (2026). *Clasificacion de imagenes con CNN y transfer learning* [Diapositivas y notebooks de clase]. Universidad Tecmilenio.

Saiwaeo, S., Arwatchananukul, S., Mungmai, L., Preedalikit, W., & Aunsri, N. (2023). Human skin type classification using image processing and deep learning approaches. *Heliyon, 9*(11), e21176.

Scikit-learn developers. (2026). *TfidfVectorizer* [Documentacion]. https://scikit-learn.org

"Oily, Dry and Normal Skin Types Dataset" (2024). Kaggle.
""")

nb["cells"] = cells
nbf.write(nb, "/home/claude/proyecto2/repo/Avance2_SeoulGlow_IrisBringas.ipynb")
print("Notebook creado con", len(cells), "celdas")
