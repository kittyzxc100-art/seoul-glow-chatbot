"""
app.py

Frontend (Streamlit) del Proyecto Final de Seoul Glow. Sigue el patron de
Clase7_Tema13_Streamlit_Flask-1.ipynb y Clase7_Tema14_Despliegue_ResNet50-1.ipynb:
esta app NUNCA importa los modelos ni logica_ia.py directamente, siempre le
habla a la API de Flask (api.py) por HTTP, usando requests.

Streamlit Community Cloud solo corre UN proceso (un solo $PORT), asi que no
hay forma de desplegar Streamlit y Flask como dos servicios separados ahi
como se hace en un entorno de desarrollo con dos terminales. La solucion
(misma idea que recomienda el curso para demos de un solo proceso): esta
misma app levanta la API de Flask en un hilo de fondo la primera vez que
corre, y le habla por localhost. En un entorno donde la API ya corre aparte
(este sandbox de desarrollo, o un futuro despliegue con dos servicios), se
puede fijar la variable de entorno API_URL y esta app usa esa en vez de
levantar su propio hilo.
"""
import os
import threading
import time

import requests
import streamlit as st

st.set_page_config(page_title="Seoul Glow - Asistente IA", page_icon="chart", layout="centered")

PUERTO_API_INTERNA = 8765


@st.cache_resource
def _iniciar_api_en_hilo_de_fondo():
    """Levanta Flask (api.py) en un hilo daemon dentro del MISMO proceso de
    Streamlit. st.cache_resource asegura que esto corra una sola vez por
    proceso, aunque Streamlit vuelva a ejecutar el script en cada
    interaccion del usuario."""
    import api as api_module

    def _correr():
        api_module.app.run(host="127.0.0.1", port=PUERTO_API_INTERNA, debug=False, use_reloader=False)

    hilo = threading.Thread(target=_correr, daemon=True)
    hilo.start()
    # Pequenia espera a que el servidor quede listo antes de la primera
    # llamada real (evita una falla de conexion en la primera interaccion).
    #
    # OJO: en un despliegue nuevo (donde el modelo de imagen todavia no
    # esta en disco), esta PRIMERA llamada a /health puede disparar, dentro
    # del mismo request, la descarga del modelo (~133MB) desde el GitHub
    # Release (ver inferencia_imagen.modelo_disponible). Eso tarda bastante
    # mas que un health check normal: el timeout por intento es generoso
    # (3 minutos) y se atrapan tanto errores de conexion (el servidor
    # todavia no levanta el socket, dura menos de un segundo) como timeouts
    # de lectura (el socket ya acepto la conexion pero la respuesta tarda
    # porque esta descargando/cargando el modelo). Sin esto, la primera vez
    # que corre en un despliegue limpio la app entera truena con un
    # ReadTimeout sin atrapar (encontrado al desplegar de verdad en
    # Streamlit Community Cloud, no en este sandbox, donde el modelo ya
    # estaba en disco en todas las pruebas anteriores).
    for _ in range(30):
        try:
            requests.get(f"http://127.0.0.1:{PUERTO_API_INTERNA}/health", timeout=180)
            break
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            time.sleep(0.5)
    return True


API_URL = os.environ.get("API_URL")
if not API_URL:
    _iniciar_api_en_hilo_de_fondo()
    API_URL = f"http://127.0.0.1:{PUERTO_API_INTERNA}"


def _api_get(ruta, **kwargs):
    return requests.get(f"{API_URL}{ruta}", timeout=kwargs.pop("timeout", 10), **kwargs)


def _api_post(ruta, **kwargs):
    return requests.post(f"{API_URL}{ruta}", timeout=kwargs.pop("timeout", 30), **kwargs)


# --------------------------------------------------------------------- #
# Estado de la sesion (por visitante, como pide el patron del curso)
# --------------------------------------------------------------------- #
if "session_id" not in st.session_state:
    try:
        r = _api_post("/nueva-sesion")
        st.session_state.session_id = r.json()["session_id"]
    except requests.exceptions.RequestException:
        st.session_state.session_id = None

if "historial" not in st.session_state:
    st.session_state.historial = []  # lista de dicts {rol, texto, razon, capa}


st.title("Seoul Glow - Asistente de skincare con IA")
st.caption(
    "Proyecto Final - Iris Bringas - Programacion para la Inteligencia Artificial. "
    "Integra NLP (deteccion de intencion), vision por computadora (tipo de piel por "
    "foto) y un agente inteligente hibrido (reactivo + deliberativo con memoria)."
)

tab_chat, tab_foto, tab_estado = st.tabs(["Chat", "Clasificador de piel (solo foto)", "Estado del sistema"])

# --------------------------------------------------------------------- #
# TAB 1: chat multimodal (texto + foto opcional), hablando con /chat
# --------------------------------------------------------------------- #
with tab_chat:
    if st.session_state.session_id is None:
        st.error(
            "No se pudo conectar con el backend (API Flask). Si estas corriendo "
            "esto en local, revisa que api.py este disponible; si es un despliegue, "
            "espera unos segundos y recarga la pagina."
        )
    else:
        for turno in st.session_state.historial:
            with st.chat_message(turno["rol"]):
                st.write(turno["texto"])
                if turno["rol"] == "assistant" and turno.get("razon"):
                    with st.expander(f"Como decidio esto el agente (capa {turno['capa']})"):
                        st.write(turno["razon"])

        imagen_subida = st.file_uploader(
            "Adjuntar una foto de tu piel (opcional)", type=["png", "jpg", "jpeg"], key="uploader_chat"
        )
        mensaje = st.chat_input("Escribe tu mensaje a Seoul Glow...")

        if mensaje:
            st.session_state.historial.append({"rol": "user", "texto": mensaje})
            with st.chat_message("user"):
                st.write(mensaje)
                if imagen_subida:
                    st.image(imagen_subida, width=200)

            with st.chat_message("assistant"):
                with st.spinner("Pensando..."):
                    try:
                        archivos = None
                        if imagen_subida is not None:
                            archivos = {"imagen": (imagen_subida.name, imagen_subida.getvalue())}
                        r = _api_post(
                            "/chat",
                            data={"session_id": st.session_state.session_id, "mensaje": mensaje},
                            files=archivos,
                        )
                        if r.status_code == 200:
                            datos = r.json()
                            st.write(datos["respuesta"])
                            with st.expander(f"Como decidio esto el agente (capa {datos['capa_usada']})"):
                                st.write(datos["razon"])
                            st.session_state.historial.append({
                                "rol": "assistant", "texto": datos["respuesta"],
                                "razon": datos["razon"], "capa": datos["capa_usada"],
                            })
                        else:
                            error_msg = r.json().get("error", f"Error HTTP {r.status_code}")
                            st.error(error_msg)
                            st.session_state.historial.append({"rol": "assistant", "texto": f"(Error: {error_msg})"})
                    except requests.exceptions.RequestException as e:
                        st.error(f"No se pudo contactar al backend: {e}")

        if st.button("Reiniciar conversacion"):
            st.session_state.historial = []
            try:
                r = _api_post("/nueva-sesion")
                st.session_state.session_id = r.json()["session_id"]
            except requests.exceptions.RequestException:
                pass
            st.rerun()

# --------------------------------------------------------------------- #
# TAB 2: clasificador de imagen directo (sin pasar por el chat)
# --------------------------------------------------------------------- #
with tab_foto:
    st.write(
        "Sube una foto para ver directamente la prediccion del clasificador "
        "de tipo de piel (ResNet50 con transfer learning), incluyendo si la "
        "confianza alcanza el umbral o no."
    )
    foto = st.file_uploader("Foto de piel", type=["png", "jpg", "jpeg"], key="uploader_directo")
    if foto is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.image(foto, caption="Foto subida", width=250)
        with col2:
            try:
                r = _api_post("/predict-image", files={"imagen": (foto.name, foto.getvalue())})
                if r.status_code == 200:
                    datos = r.json()
                    st.metric("Tipo de piel predicho", datos["tipo_piel"])
                    st.metric("Confianza", f"{datos['confianza']:.0%}")
                    if datos["confiable"]:
                        st.success("Confianza suficiente: el agente usaria esta prediccion directamente.")
                    else:
                        st.warning(
                            "Confianza por debajo del umbral (60%): el agente pediria "
                            "confirmacion en vez de usar esta prediccion sola."
                        )
                    st.write("Distribucion completa de probabilidad:")
                    st.bar_chart(datos["distribucion"])
                elif r.status_code == 503:
                    st.info("El modelo de imagen todavia no esta disponible en este despliegue.")
                else:
                    st.error(r.json().get("error", f"Error HTTP {r.status_code}"))
            except requests.exceptions.RequestException as e:
                st.error(f"No se pudo contactar al backend: {e}")

# --------------------------------------------------------------------- #
# TAB 3: salud y metricas del backend (monitoreo, Tema 14.3)
# --------------------------------------------------------------------- #
with tab_estado:
    if st.button("Actualizar estado"):
        st.rerun()
    try:
        salud = _api_get("/health").json()
        metricas = _api_get("/metrics").json()

        st.subheader("Modelos cargados")
        c1, c2 = st.columns(2)
        c1.metric("Clasificador de texto", "listo" if salud["modelos"]["clasificador_texto"] else "no disponible")
        c2.metric("Clasificador de imagen", "listo" if salud["modelos"]["clasificador_imagen"] else "no disponible")

        st.subheader("Metricas de uso")
        c1, c2, c3 = st.columns(3)
        c1.metric("Solicitudes", metricas["solicitudes"])
        c2.metric("Tasa de error", f"{metricas['tasa_error']:.1%}")
        c3.metric("Sesiones activas", metricas["sesiones_activas"])
        c1.metric("Latencia promedio", f"{metricas['latencia_promedio_ms']:.0f} ms")
        c2.metric("Latencia p95", f"{metricas['latencia_p95_ms']:.0f} ms")
        conf = metricas["confianza_promedio"]
        c3.metric("Confianza promedio", f"{conf:.0%}" if conf is not None else "N/A")
        st.caption(f"Tiempo activo: {metricas['tiempo_activo_s']/60:.1f} minutos")
    except requests.exceptions.RequestException as e:
        st.error(f"No se pudo contactar al backend: {e}")
