"""
inferencia_imagen.py

Envoltura delgada para cargar y usar el clasificador de imagen de tipo de
piel ENTRENADO EN ESTE Proyecto Final (clasificador_imagen_v2.py, dataset
completo + mas epocas, ver retroalimentacion del Avance 2). Se separa de
chatbot_v2.py (que sigue apuntando al modelo del Avance 2, por honestidad
con lo que efectivamente se entrego en esa fecha) para que agente.py, api.py
y las pruebas del Proyecto Final usen siempre el modelo v2.

La logica de carga perezosa y la forma de predecir son las mismas que ya se
usaban en chatbot_v2.py; aqui solo cambia la ruta del modelo y se agrega el
umbral de confianza que pidio el profesor.
"""
import os

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELOS_DIR = os.path.join(BASE_DIR, "..", "modelos")
MODELO_PATH = os.path.join(MODELOS_DIR, "clasificador_imagen_resnet50_v2.keras")

# El archivo del modelo pesa ~133 MB, por arriba del limite de 100 MB de un
# push normal de git (y del limite de la subida por arrastrar-y-soltar de
# GitHub). Por eso NO vive en el repositorio de git: se sube una sola vez
# como "asset" de un GitHub Release (eso si admite archivos grandes, sin
# necesidad de Git LFS ni de una cuenta nueva) y esta funcion lo descarga
# la primera vez que el servicio arranca sin el archivo local. Descargas
# siguientes no hacen falta porque queda guardado en disco.
MODELO_URL = (
    "https://github.com/kittyzxc100-art/seoul-glow-chatbot/releases/"
    "download/modelo-imagen-v2/clasificador_imagen_resnet50_v2.keras"
)

CLASES_IMG = ["dry", "normal", "oily"]
MAPA_CLASES_IMG = {"dry": "seca", "normal": "normal", "oily": "grasa"}
IMG_SIZE = 96

# Umbral de confianza pedido explicitamente por el profesor en la
# retroalimentacion del Avance 2: "agrega un umbral de confianza para que
# el asistente pida confirmacion cuando no este seguro". Se calibro
# revisando la distribucion de confianza del propio conjunto de prueba
# (ver histograma_confianza_imagen_v2.png y metricas_clasificador_imagen_v2.csv).
UMBRAL_CONFIANZA_IMAGEN = 0.60

_modelo = None
_descarga_fallo = None  # guarda el motivo si la descarga ya fallo una vez


def _descargar_modelo():
    global _descarga_fallo
    import requests

    os.makedirs(MODELOS_DIR, exist_ok=True)
    tmp_path = MODELO_PATH + ".descargando"
    try:
        with requests.get(MODELO_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
        os.replace(tmp_path, MODELO_PATH)
    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        _descarga_fallo = str(e)
        raise


def _cargar_modelo():
    global _modelo
    if _modelo is None:
        import tensorflow as tf
        from tensorflow.keras.applications.resnet50 import preprocess_input
        if not os.path.exists(MODELO_PATH):
            _descargar_modelo()
        # El modelo incluye una capa Lambda(preprocess_input); Keras 3
        # necesita que se le indique explicitamente donde esta esa funcion
        # al reconstruir el modelo desde disco.
        _modelo = tf.keras.models.load_model(
            MODELO_PATH, custom_objects={"preprocess_input": preprocess_input}
        )
    return _modelo


def modelo_disponible() -> bool:
    """True si el modelo ya esta en disco O si se puede descargar ahora
    mismo del GitHub Release. No descarga de mas: solo intenta una vez por
    proceso (si ya fallo, no insiste en cada /health)."""
    if os.path.exists(MODELO_PATH):
        return True
    if _descarga_fallo is not None:
        return False
    try:
        _descargar_modelo()
        return True
    except Exception:
        return False


def predecir_tipo_piel(ruta_imagen: str):
    """Recibe la ruta a una foto y regresa un diccionario con la
    prediccion, la confianza, y si esa confianza alcanza el umbral o no.
    El vocabulario de salida (seca/normal/grasa) es el mismo que ya usan
    TIPO_PIEL y RUTINAS en intenciones.py."""
    from PIL import Image

    modelo = _cargar_modelo()
    img = Image.open(ruta_imagen).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.array(img)[None, ...].astype("float32")
    proba = modelo.predict(x, verbose=0)[0]
    i_mejor = int(np.argmax(proba))
    clase_en = CLASES_IMG[i_mejor]
    confianza = float(proba[i_mejor])
    return {
        "tipo_piel": MAPA_CLASES_IMG[clase_en],
        "confianza": confianza,
        "confiable": confianza >= UMBRAL_CONFIANZA_IMAGEN,
        "distribucion": {MAPA_CLASES_IMG[c]: float(p) for c, p in zip(CLASES_IMG, proba)},
    }
