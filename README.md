# Seoul Glow - Proyecto Final

Asistente inteligente de skincare para Seoul Glow (boutique en linea de
K-beauty), Proyecto Final de la materia Programacion para la Inteligencia
Artificial. Integra procesamiento de lenguaje natural (deteccion de
intencion), vision por computadora (clasificador de tipo de piel) y un
agente inteligente hibrido, servidos como una aplicacion web (Streamlit +
API REST en Flask).

**App desplegada:** https://seoul-glow-chatbot-pt2mxgnhbjhfgb2aixgwsq.streamlit.app

## Estructura del repositorio

```
codigo/
  intenciones.py             - base de conocimiento (intenciones, rutinas, precios)
  chatbot_v1.py               - version con reglas (Avance 1)
  chatbot_v2.py                - version con clasificadores entrenados (Avance 2)
  clasificador_texto.py       - entrenamiento del clasificador de intencion (TF-IDF + SVM)
  preprocesamiento.py         - tokenizacion/normalizacion/stopwords/stemming
  clasificador_imagen_v2.py   - entrenamiento del clasificador de imagen (Proyecto Final)
  inferencia_imagen.py        - carga y usa el clasificador de imagen ya entrenado
  agente.py                   - AGENTE HIBRIDO (Proyecto Final): capa reactiva + deliberativa
  logica_ia.py                 - backend compartido: sesiones, metricas, logging
  api.py                        - API REST (Flask)
  app.py                        - frontend (Streamlit)
  analizar_umbral.py / grad_cam.py - scripts de analisis (no corren en el servicio desplegado)
  modelos/                      - copia de los .joblib que chatbot_v2.py espera en esta ruta
                                  exacta (no es el modelo de imagen, ese va en el modelos/
                                  de la raiz, ver abajo)

modelos/      - modelos entrenados: los .joblib del clasificador de texto SI estan aqui;
                el .keras del clasificador de imagen (~133 MB) NO esta aqui, se sube
                aparte como GitHub Release (ver seccion de abajo)
datos/        - metricas y reportes (csv/txt) de cada modelo entrenado
graficas/     - matrices de confusion, curvas de entrenamiento, Grad-CAM, diagrama de arquitectura
entrega/      - entrega original del Avance de proyecto 2 (sin tocar, referencia historica)
build_doc/    - script que genera documento_final_proyecto.docx/.pdf a partir del markdown

documento_final_borrador.md   - fuente (markdown) del documento tecnico final
documento_final_proyecto.pdf  - documento tecnico final (entregable)
documento_final_proyecto.docx - mismo documento, editable en Word
requirements.txt
.streamlit/config.toml
```

## Importante al desplegar en Streamlit Community Cloud

Al crear la app ahi, en **"Advanced settings"** (antes de darle "Deploy"),
elegir manualmente **Python 3.11 o 3.12**. Community Cloud NO respeta un
archivo `runtime.txt` para esto (se ignora), y su version por defecto en
este momento (Python 3.14) todavia no es compatible con TensorFlow ni con
la version de Streamlit que usa este proyecto. Si no se elige la version
de Python a mano en ese dialogo, el despliegue falla.

## Correr en local

```bash
pip install -r requirements.txt
cd codigo
streamlit run app.py
```

`app.py` levanta la API de Flask en un hilo de fondo automaticamente (para
que un solo proceso de Streamlit Community Cloud alcance para todo). Si se
prefiere correr la API aparte (dos terminales, util para depurar), definir
la variable de entorno `API_URL` antes de `streamlit run app.py`:

```bash
cd codigo
python3 api.py                          # terminal 1, puerto 5000 por defecto
API_URL=http://localhost:5000 streamlit run app.py   # terminal 2
```

## El modelo de imagen (clasificador_imagen_resnet50_v2.keras)

Este archivo pesa cerca de 133 MB, arriba del limite de 100 MB de un push
normal de git (y de la subida por arrastrar-y-soltar de GitHub). Por eso
NO vive en este repositorio de git. En vez de eso:

1. Se sube UNA sola vez como archivo adjunto ("asset") de un GitHub
   Release de este mismo repositorio, con el tag exacto `modelo-imagen-v2`.
2. `inferencia_imagen.py` lo descarga automaticamente la primera vez que
   arranca la app, si no lo encuentra ya guardado localmente.

Pasos para publicar el Release (una sola vez, desde el navegador):

1. En la pagina del repositorio en GitHub, ir a **Releases** (barra
   lateral derecha) y despues **Create a new release** (o **Draft a new
   release**).
2. En **Choose a tag**, escribir exactamente `modelo-imagen-v2` y elegir
   "Create new tag: modelo-imagen-v2 on publish".
3. Poner un titulo, por ejemplo "Modelo de clasificador de imagen v2".
4. Arrastrar el archivo `clasificador_imagen_resnet50_v2.keras` (que esta
   en la carpeta `modelos/` de este proyecto) al area de "Attach binaries
   by dropping them here".
5. Dar clic en **Publish release**.

## Reentrenar el clasificador de imagen desde cero

Requiere el dataset de Kaggle ("Oily, Dry and Normal Skin Types Dataset")
descomprimido en `../dataset_raw/Oily-Dry-Skin-Types/` (train/valid/test) y
los pesos de ImageNet convertidos (`pretrained/convertir_pesos_resnet50.py`,
ver docstring de ese archivo para el porque de la conversion manual).
Despues: `python3 codigo/clasificador_imagen_v2.py`.
