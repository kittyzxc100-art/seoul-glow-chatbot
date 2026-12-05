"""
api.py

Backend REST (Flask) del Proyecto Final de Seoul Glow. Sigue el patron de
Clase7_Tema14_Despliegue_ResNet50-1.ipynb: logica_ia.py carga los modelos
UNA sola vez al importarse (no en cada request), y este archivo solo expone
esa logica como endpoints HTTP. app.py (Streamlit) nunca importa los
modelos directamente, siempre llama a esta API con requests.

Endpoints:
  GET  /health         - confirma que la API vive y que modelos quedaron cargados
  GET  /metrics         - solicitudes, errores, tasa_error, latencias, confianza_promedio
  POST /chat             - {session_id, mensaje} [+ imagen opcional por archivo]
  POST /predict-image  - solo clasificacion de imagen, sin pasar por el chat
  POST /nueva-sesion   - genera un session_id nuevo
"""
import os
import uuid

from flask import Flask, jsonify, request
from werkzeug.utils import secure_filename

import logica_ia

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB, igual que el patron del curso

EXTENSIONES_PERMITIDAS = {"png", "jpg", "jpeg"}
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "uploads_tmp")
os.makedirs(UPLOAD_DIR, exist_ok=True)


def _extension_valida(nombre_archivo: str) -> bool:
    return "." in nombre_archivo and nombre_archivo.rsplit(".", 1)[1].lower() in EXTENSIONES_PERMITIDAS


def _guardar_imagen_subida(archivo) -> str:
    nombre = secure_filename(archivo.filename)
    if not nombre or not _extension_valida(nombre):
        raise ValueError("Formato de imagen no permitido (solo png, jpg, jpeg).")
    ruta = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}_{nombre}")
    archivo.save(ruta)
    return ruta


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"estado": "ok", "modelos": logica_ia.estado_modelos()})


@app.route("/metrics", methods=["GET"])
def metrics():
    return jsonify(logica_ia.obtener_metricas())


@app.route("/nueva-sesion", methods=["POST"])
def nueva_sesion():
    return jsonify({"session_id": logica_ia.nueva_sesion()})


@app.route("/chat", methods=["POST"])
def chat():
    # get_json(silent=True) nunca lanza excepcion, aunque el Content-Type
    # no sea application/json (p. ej. cuando el request es multipart/form-data
    # porque trae una imagen) -- a diferencia de request.json, que SI lanza
    # un 415 en ese caso. Por eso aqui nunca se usa request.json directo.
    cuerpo_json = request.get_json(silent=True) or {}
    session_id = request.form.get("session_id") or cuerpo_json.get("session_id")
    mensaje = request.form.get("mensaje") or cuerpo_json.get("mensaje")

    if not session_id:
        return jsonify({"error": "Falta session_id. Usa POST /nueva-sesion primero."}), 400
    if not mensaje:
        return jsonify({"error": "Falta 'mensaje'."}), 400

    ruta_imagen = None
    try:
        if "imagen" in request.files and request.files["imagen"].filename:
            ruta_imagen = _guardar_imagen_subida(request.files["imagen"])

        resultado = logica_ia.procesar_mensaje(session_id, mensaje, ruta_imagen)
        return jsonify({
            "respuesta": resultado["respuesta"],
            "accion": resultado["accion"],
            "capa_usada": resultado["capa_usada"],
            "razon": resultado["razon"],
        })
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Error interno procesando el mensaje: {e}"}), 500
    finally:
        if ruta_imagen and os.path.exists(ruta_imagen):
            os.remove(ruta_imagen)


@app.route("/predict-image", methods=["POST"])
def predict_image():
    if "imagen" not in request.files or not request.files["imagen"].filename:
        return jsonify({"error": "Falta el archivo 'imagen'."}), 400

    ruta_imagen = None
    try:
        ruta_imagen = _guardar_imagen_subida(request.files["imagen"])
        resultado = logica_ia.clasificar_imagen_independiente(ruta_imagen)
        return jsonify(resultado)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        return jsonify({"error": f"Error interno clasificando la imagen: {e}"}), 500
    finally:
        if ruta_imagen and os.path.exists(ruta_imagen):
            os.remove(ruta_imagen)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
