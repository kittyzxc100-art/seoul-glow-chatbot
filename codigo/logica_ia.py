"""
logica_ia.py

El "cerebro" compartido de la aplicacion del Proyecto Final: todo lo que
sabe hacer el sistema de IA de Seoul Glow (chatbot con agente hibrido +
clasificador de imagen), en un solo lugar que se carga UNA vez. api.py
(Flask) importa este modulo y lo expone como endpoints REST; app.py
(Streamlit) nunca importa esto directamente, solo le habla a la API por
HTTP (mismo patron que Clase7_Tema14_Despliegue_ResNet50-1.ipynb).

Responsabilidades:
  - Mantener un AgenteSeoulGlow por sesion (session_id), para que la
    memoria de cada clienta (ver agente.py) no se mezcle con la de otra.
  - Medir lo que pide un endpoint /metrics real: solicitudes, errores,
    tasa de error, latencia promedio y p95, confianza promedio, tiempo activo.
  - Registrar cada interaccion en un archivo de log, para poder revisar
    despues que paso (trazabilidad), sin depender de que alguien haya
    estado viendo la terminal en el momento.
"""
import logging
import os
import threading
import time
import uuid
from collections import deque

from agente import AgenteSeoulGlow
import inferencia_imagen

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(BASE_DIR, "..", "seoul_glow.log")

logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("seoul_glow")


# --------------------------------------------------------------------- #
# Sesiones: una instancia de AgenteSeoulGlow por clienta (session_id lo
# genera y conserva el frontend, p. ej. en st.session_state de Streamlit).
# --------------------------------------------------------------------- #
_agentes_por_sesion: dict[str, AgenteSeoulGlow] = {}
_lock = threading.Lock()


def _obtener_agente(session_id: str) -> AgenteSeoulGlow:
    with _lock:
        if session_id not in _agentes_por_sesion:
            _agentes_por_sesion[session_id] = AgenteSeoulGlow()
        return _agentes_por_sesion[session_id]


def nueva_sesion() -> str:
    return str(uuid.uuid4())


# --------------------------------------------------------------------- #
# Metricas: contadores simples y protegidos por lock, igual idea que el
# /metrics del notebook de despliegue (solicitudes, errores, tasa_error,
# latencia_promedio_ms, latencia_p95_ms, confianza_promedio, tiempo_activo_s).
# --------------------------------------------------------------------- #
_inicio = time.time()
_solicitudes = 0
_errores = 0
_latencias_ms = deque(maxlen=500)
_confianzas = deque(maxlen=500)
_metricas_lock = threading.Lock()


def _registrar_metrica(latencia_ms: float, confianza: float | None, error: bool):
    with _metricas_lock:
        global _solicitudes, _errores
        _solicitudes += 1
        if error:
            _errores += 1
        _latencias_ms.append(latencia_ms)
        if confianza is not None:
            _confianzas.append(confianza)


def obtener_metricas() -> dict:
    with _metricas_lock:
        n = len(_latencias_ms)
        lat_ordenadas = sorted(_latencias_ms)
        p95 = lat_ordenadas[int(0.95 * (n - 1))] if n else 0.0
        return {
            "solicitudes": _solicitudes,
            "errores": _errores,
            "tasa_error": (_errores / _solicitudes) if _solicitudes else 0.0,
            "latencia_promedio_ms": (sum(_latencias_ms) / n) if n else 0.0,
            "latencia_p95_ms": p95,
            "confianza_promedio": (sum(_confianzas) / len(_confianzas)) if _confianzas else None,
            "tiempo_activo_s": time.time() - _inicio,
            "sesiones_activas": len(_agentes_por_sesion),
        }


def estado_modelos() -> dict:
    """Para /health: confirma que lo que debe estar cargado, esta cargado."""
    texto_ok = True
    try:
        from chatbot_v2 import _clasificador_intencion  # noqa: F401
    except Exception:
        texto_ok = False
    return {
        "clasificador_texto": texto_ok,
        "clasificador_imagen": inferencia_imagen.modelo_disponible(),
        "umbral_confianza_imagen": inferencia_imagen.UMBRAL_CONFIANZA_IMAGEN,
    }


# --------------------------------------------------------------------- #
# Las dos operaciones que expone la API
# --------------------------------------------------------------------- #
def procesar_mensaje(session_id: str, mensaje: str, ruta_imagen: str = None) -> dict:
    t0 = time.perf_counter()
    error = False
    try:
        agente = _obtener_agente(session_id)
        resultado = agente.actuar(mensaje, ruta_imagen)
        confianza = None
        detalle = resultado.get("detalle", {})
        if detalle.get("imagen"):
            confianza = detalle["imagen"]["confianza"]
        elif "confianza_intencion" in detalle:
            confianza = detalle["confianza_intencion"]
        logger.info(
            "sesion=%s accion=%s capa=%s mensaje=%r imagen=%s",
            session_id, resultado["accion"], resultado["capa_usada"], mensaje, bool(ruta_imagen),
        )
        return resultado
    except Exception:
        error = True
        logger.exception("Error procesando mensaje de sesion=%s", session_id)
        raise
    finally:
        _registrar_metrica((time.perf_counter() - t0) * 1000, confianza if not error else None, error)


def clasificar_imagen_independiente(ruta_imagen: str) -> dict:
    """Clasificacion de imagen SIN pasar por el chat, para una pestania de
    'sube tu foto' directa en el frontend."""
    t0 = time.perf_counter()
    error = False
    try:
        resultado = inferencia_imagen.predecir_tipo_piel(ruta_imagen)
        logger.info("clasificacion_directa tipo=%s confianza=%.3f", resultado["tipo_piel"], resultado["confianza"])
        return resultado
    except Exception:
        error = True
        logger.exception("Error clasificando imagen")
        raise
    finally:
        _registrar_metrica((time.perf_counter() - t0) * 1000, None, error)
