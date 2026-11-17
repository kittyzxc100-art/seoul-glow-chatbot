"""
chatbot_v2.py

Extension del asistente de Seoul Glow para el Avance de proyecto 2: la
misma base de conocimiento y la misma ruta de seguridad del Avance 1
(intenciones.py, sin tocar la logica de alerta_seguridad), pero con dos
piezas entrenadas en vez de solo reglas:

  - deteccion de intencion por un clasificador SVM sobre TF-IDF
    (clasificador_texto.py / modelos/clasificador_intencion_svm.joblib),
    en lugar de (o junto con) la interseccion de raices del Avance 1.
  - una entidad tipo_piel que ahora tambien puede venir de una FOTO, via
    el clasificador de imagen con transfer learning (ResNet50) entrenado
    en clasificador_imagen.py, ademas de la deteccion por texto que ya
    existia.

Decision de diseno (misma logica del Avance 1): alerta_seguridad sigue
siendo una regla dura, revisada antes que cualquier clasificador y nunca
reemplazada por un modelo estadistico. Un falso negativo ahi tiene
consecuencias reales para la piel de una clienta, y ni el clasificador de
texto ni el de imagen fueron entrenados pensando en reconocer eso, asi que
no es su trabajo.
"""
import os

import joblib
import numpy as np

from intenciones import (
    FALLBACK, PALABRAS_ALERTA, MENSAJE_ALERTA,
    TIPO_PIEL, PRODUCTOS, INGREDIENTES, PRECIOS, RUTINAS, INFO_INGREDIENTES,
)
from chatbot_v1 import normalizar, _buscar_en_diccionario
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELOS_DIR = os.path.join(BASE_DIR, "modelos")

# ---------------------------------------------------------------------------
# Clasificador de intencion (texto): TF-IDF + SVM entrenado en
# clasificador_texto.py, reentrenado sobre el 100% del dataset etiquetado.
# ---------------------------------------------------------------------------
_vectorizador = joblib.load(os.path.join(MODELOS_DIR, "vectorizador_tfidf.joblib"))
_clasificador_intencion = joblib.load(os.path.join(MODELOS_DIR, "clasificador_intencion_svm.joblib"))

from preprocesamiento import preprocesar as _preprocesar_texto_ml


def detectar_intencion_ml(mensaje: str, umbral_confianza: float = 0.30) -> str:
    """Igual que detectar_intencion() del Avance 1 pero con el SVM
    entrenado en vez de interseccion de raices. Si la probabilidad de la
    clase mas probable no supera el umbral, se regresa 'fallback' en vez
    de forzar una intencion de baja confianza (mismo espiritu que el
    umbral de coincidencias del Avance 1)."""
    texto_proc = _preprocesar_texto_ml(mensaje)
    X = _vectorizador.transform([texto_proc])
    proba = _clasificador_intencion.predict_proba(X)[0]
    clases = _clasificador_intencion.classes_
    i_mejor = int(np.argmax(proba))
    mejor, confianza = clases[i_mejor], float(proba[i_mejor])
    return mejor if confianza >= umbral_confianza else "fallback", confianza


# ---------------------------------------------------------------------------
# Clasificador de imagen (tipo de piel): ResNet50 + transfer learning,
# entrenado en clasificador_imagen.py.
# ---------------------------------------------------------------------------
_CLASES_IMG = ["dry", "normal", "oily"]
_MAPA_CLASES_IMG = {"dry": "seca", "normal": "normal", "oily": "grasa"}
_modelo_imagen = None  # carga perezosa: TensorFlow tarda en importar


def _cargar_modelo_imagen():
    global _modelo_imagen
    if _modelo_imagen is None:
        import tensorflow as tf
        from tensorflow.keras.applications.resnet50 import preprocess_input
        # El modelo incluye una capa Lambda(preprocess_input); Keras 3 no
        # puede reconstruir una funcion arbitraria al cargar sin que se le
        # indique explicitamente donde esta.
        _modelo_imagen = tf.keras.models.load_model(
            os.path.join(MODELOS_DIR, "clasificador_imagen_resnet50.keras"),
            custom_objects={"preprocess_input": preprocess_input},
        )
    return _modelo_imagen


def predecir_tipo_piel_desde_imagen(ruta_imagen: str):
    """Recibe la ruta a una foto de piel/rostro y regresa (tipo_piel,
    confianza) usando el vocabulario de TIPO_PIEL (seca/normal/grasa),
    el mismo que ya consume RUTINAS en el Avance 1."""
    import tensorflow as tf
    from PIL import Image

    modelo = _cargar_modelo_imagen()
    img = Image.open(ruta_imagen).convert("RGB").resize((96, 96))
    x = np.array(img)[None, ...].astype("float32")
    proba = modelo.predict(x, verbose=0)[0]
    i_mejor = int(np.argmax(proba))
    clase_en = _CLASES_IMG[i_mejor]
    return _MAPA_CLASES_IMG[clase_en], float(proba[i_mejor])


# ---------------------------------------------------------------------------
# Entidades (igual que Avance 1, por diccionario + regex; no es la parte
# que este avance pide entrenar).
# ---------------------------------------------------------------------------
def extraer_entidades(mensaje: str) -> dict:
    texto = normalizar(mensaje)
    entidades = {}
    tipo_piel = _buscar_en_diccionario(texto, TIPO_PIEL)
    if tipo_piel:
        entidades["tipo_piel"] = tipo_piel
    producto = _buscar_en_diccionario(texto, PRODUCTOS)
    if producto:
        entidades["producto"] = producto
    ingrediente = _buscar_en_diccionario(texto, INGREDIENTES)
    if ingrediente:
        entidades["ingrediente"] = ingrediente
    pedido = re.search(r"\b\d{6}\b", texto)
    if pedido:
        entidades["numero_pedido"] = pedido.group()
    return entidades


def detectar_alerta(mensaje: str) -> bool:
    """Regla dura, SIN CAMBIOS respecto al Avance 1: se revisa antes que
    cualquier clasificador entrenado y nunca se reemplaza por un modelo."""
    texto = normalizar(mensaje)
    return any(p in texto for p in PALABRAS_ALERTA)


historial = []


def responder_multimodal(mensaje: str, ruta_imagen: str = None) -> dict:
    """Version multimodal de responder(): si se adjunta una foto, su
    prediccion de tipo de piel tiene prioridad sobre lo que diga el texto
    para la entidad tipo_piel (una foto es evidencia mas directa que una
    autodescripcion). Si no hay foto, el comportamiento es identico al
    Avance 1, solo que con el clasificador de intencion entrenado."""
    info_imagen = None

    if detectar_alerta(mensaje):
        intencion, confianza = "alerta_seguridad", 1.0
        entidades = extraer_entidades(mensaje)
        respuesta = MENSAJE_ALERTA
    else:
        intencion, confianza = detectar_intencion_ml(mensaje)
        entidades = extraer_entidades(mensaje)

        if ruta_imagen:
            tipo_img, conf_img = predecir_tipo_piel_desde_imagen(ruta_imagen)
            info_imagen = {"tipo_piel_predicho": tipo_img, "confianza": conf_img}
            entidades["tipo_piel"] = tipo_img  # la foto manda sobre el texto

        if intencion == "fallback":
            respuesta = FALLBACK

        elif intencion == "consultar_rutina":
            tipo = entidades.get("tipo_piel")
            if tipo in RUTINAS:
                prefijo = ""
                if info_imagen:
                    prefijo = (
                        f"Por la foto que mandaste, tu piel se ve tipo "
                        f"{tipo} (confianza {info_imagen['confianza']:.0%}). "
                    )
                respuesta = f"{prefijo}Para piel {tipo.replace('_', ' ')}: {RUTINAS[tipo]}"
            else:
                respuesta = (
                    "Cuentame, tu piel es grasa, seca, mixta, sensible, "
                    "normal o con tendencia a acne? Tambien puedes "
                    "mandarme una foto y te digo que rutina te conviene."
                )

        elif intencion == "consultar_ingredientes":
            ingr = entidades.get("ingrediente")
            respuesta = INFO_INGREDIENTES.get(ingr) or (
                "Sobre que ingrediente quieres saber? Por ejemplo "
                "niacinamida, acido hialuronico, centella asiatica, "
                "mucina de caracol, retinol o vitamina C."
            )

        elif intencion == "consultar_precio":
            prod = entidades.get("producto")
            if prod in PRECIOS:
                respuesta = f"El {prod.replace('_', ' ')} cuesta ${PRECIOS[prod]} MXN."
            else:
                respuesta = (
                    "De que producto quieres el precio? limpiador, tonico, "
                    "serum, mascarilla, protector solar o crema."
                )

        elif intencion == "consultar_envio":
            respuesta = (
                "Hacemos envios a todo Mexico: llegan en 3 a 5 dias "
                "habiles con guia rastreable. El envio cuesta $99 MXN y es "
                "gratis en compras mayores a $800 MXN."
            )

        elif intencion == "soporte_posventa":
            pedido = entidades.get("numero_pedido")
            if pedido:
                respuesta = (
                    f"Ya tengo tu pedido {pedido}. Cuentame que paso "
                    "(producto incompleto, cambio o devolucion) y te doy "
                    "los siguientes pasos; tienes 5 dias desde que lo "
                    "recibiste para cambios o devoluciones."
                )
            else:
                respuesta = (
                    "Para ayudarte con tu cambio, devolucion o pedido, "
                    "pasame tu numero de pedido (6 digitos)."
                )

        elif intencion == "saludo":
            respuesta = (
                "Hola, soy el asistente virtual de Seoul Glow. Puedo "
                "ayudarte con rutinas, ingredientes, precios, envios y "
                "cambios. En que te ayudo?"
            )

        elif intencion == "despedida":
            respuesta = "Gracias por escribir a Seoul Glow. Que tengas un dia con mucho glow."

        else:
            respuesta = FALLBACK

    turno = {
        "usuario": mensaje, "imagen": ruta_imagen, "intencion": intencion,
        "confianza_intencion": confianza, "entidades": entidades,
        "info_imagen": info_imagen, "bot": respuesta,
    }
    historial.append(turno)
    return turno


if __name__ == "__main__":
    pruebas = [
        ("Hola buenas tardes", None),
        ("Que rutina me recomiendan?", None),
        ("Cuanto cuesta el serum de niacinamida", None),
        ("Se me irrito la piel con el tonico", None),
    ]
    for msg, img in pruebas:
        t = responder_multimodal(msg, img)
        print(f"Tu: {msg}")
        print(f"Bot ({t['intencion']}, conf={t['confianza_intencion']:.2f}): {t['bot']}\n")
