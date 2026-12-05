# Guion para el video de demostracion (5-10 min)

Grabalo tu misma (pantalla + voz), idealmente ya con la app desplegada en
Streamlit Community Cloud (URL publica real). Si todavia no esta
desplegada cuando quieras practicar, puedes grabar un ensayo en local
(`streamlit run app.py`) y regrabar la version final con la URL publica
una vez que el despliegue este listo.

## 0. Antes de grabar

- Ten abiertas 2-3 fotos de prueba (una de piel claramente grasa/seca si
  tienes, o usa cualquier foto de rostro) para la parte de vision.
- Ten listo el enlace al repositorio de GitHub por si lo quieres mostrar.
- Habla con calma, no hace falta leer un guion palabra por palabra: estos
  son los PUNTOS que debe tocar el video, no un libreto exacto.

## 1. Introduccion (30-45 seg)

- Quien eres, materia, y que es Seoul Glow en una frase (tienda en linea
  de skincare coreano).
- Que hace la app: "un asistente que integra lenguaje natural, vision por
  computadora y un agente inteligente para recomendar rutinas de
  skincare".

## 2. Mostrar la URL publica funcionando (20 seg)

- Abre la URL real de Streamlit Community Cloud (no localhost) para dejar
  claro que esta desplegada de verdad, no solo corriendo en tu compu.

## 3. Demo de NLP / chatbot (1-2 min)

- Escribe un saludo, muestra la respuesta.
- Pregunta algo de precio o ingredientes (p. ej. "que hace la
  niacinamida?") para mostrar deteccion de intencion.
- Pregunta por una rutina mencionando un tipo de piel en el texto (p. ej.
  "tengo la piel grasa, que rutina me recomiendan?") y muestra que
  responde con la rutina correcta.
- Abre el expander "Como decidio esto el agente" para mostrar que el
  sistema explica su propio razonamiento (esto es parte del agente, no
  solo el chatbot).

## 4. Demo de vision por computadora (1-2 min)

- Ve a la pestania "Clasificador de piel (solo foto)".
- Sube una foto y muestra la prediccion (tipo de piel + porcentaje de
  confianza) y la barra de distribucion de probabilidad.
- Si tienes una foto donde la confianza salga BAJA (debajo del 60%),
  muestralo explicitamente: es el umbral de confianza que pidio el
  profesor en la retroalimentacion del Avance 2, y es importante que el
  video lo muestre funcionando, no solo mencionarlo.

## 5. Demo del agente pidiendo confirmacion (1 min)

- Vuelve al chat, adjunta una foto de confianza baja junto con un mensaje
  de rutina. Muestra que el agente, en vez de adivinar, pide confirmar el
  tipo de piel.
- Esto es el momento central del video: aqui se ve el agente
  "razonando" (planeando) y no solo reaccionando.

## 6. Demo de la capa reactiva de seguridad (30-45 seg)

- Escribe algo como "se me irrito la piel con el tonico, me arde".
- Muestra que responde de inmediato con la alerta de seguridad y canaliza
  a una persona del equipo, SIN pasar por ningun clasificador. Menciona en
  una frase que esta es la capa reactiva (regla fija), sin cambios desde
  el Avance 1, a proposito.

## 7. Panel de metricas (30 seg)

- Pestania "Estado del sistema": muestra solicitudes, tasa de error,
  latencia, confianza promedio. Explica en una frase que esto es
  monitoreo en vivo del sistema ya desplegado.

## 8. Cierre (20-30 seg)

- Resume en 2-3 frases: que se integro (NLP + vision + agente hibrido),
  que se mejoro respecto al Avance 2 (dataset completo, mas epocas, umbral
  de confianza), y que esta desplegado con URL publica real.

---

## Frase sugerida para la seccion 4 (numero final real)

El entrenamiento ya termino. El numero final, honesto, es **44.03% de
accuracy** (antes 41.04% en el Avance 2). Una frase que puedes decir casi
textual en la seccion 4, que es honesta con el numero real sin sonar como
que el proyecto fallo:

> "Reentrene el clasificador con el dataset completo, no solo con una
> muestra, y el accuracy subio de 41% a 44%. Es una mejora real pero no
> espectacular, y lo digo asi de frente. Lo que si quiero que vean es el
> umbral de confianza: cuando el modelo esta seguro, acierta casi el 50%
> de las veces; cuando no esta seguro, le pide confirmacion a la clienta
> en vez de adivinar. Eso es lo que pidio el profesor y es, para mi, mas
> importante que el numero solo."

No hace falta decir el numero exacto de precision/recall en el video
(esta en el documento); con el accuracy y la idea del umbral alcanza.
