# Proyecto Final: Seoul Glow, asistente inteligente de skincare
**Iris Bringas - AL07302962 - Programacion para la Inteligencia Artificial - Prof. Mackenson Polche**

*Las metricas, capturas y resultados de este documento son siempre los reales obtenidos al correr el sistema, nunca estimados ni redondeados para verse mejor, incluyendo la URL publica final y su verificacion en vivo (seccion 7.4).*

---

## 1. Resumen ejecutivo

Seoul Glow es una tienda en linea de skincare coreano (K-beauty). A lo
largo del curso se construyo, en tres entregas, un asistente virtual para
sus clientas: primero un chatbot por reglas (Avance 1), despues la misma
base de conocimiento con un clasificador de intencion e imagen entrenados
(Avance 2, calificado 97/100), y en este Proyecto Final, todo eso
integrado en una aplicacion web real con un agente inteligente hibrido,
desplegada con una URL publica.

## 2. Planteamiento del problema

Una clienta que entra a comprar skincare coreano se enfrenta a demasiadas
opciones (decenas de productos, ingredientes con nombres poco familiares
en espaniol) sin saber cual rutina le conviene a su tipo de piel. Un
asistente de atencion humana no puede estar disponible las 24 horas, y
las clientas no siempre saben describir su piel con precision. El
problema que resuelve este proyecto es doble: (1) identificar el tipo de
piel de la clienta, por lo que ella escribe o por una foto, y (2)
recomendar la rutina y productos correctos con esa informacion, sin
arriesgar la seguridad de la clienta cuando algo sale mal (una reaccion
en la piel) o cuando la evidencia disponible es debil (una foto poco
clara).

---

## 3. Integracion multimodal y arquitectura del sistema

El Proyecto Final integra en una sola aplicacion web las tres piezas que se
fueron construyendo en los avances anteriores, mas una nueva:

1. **NLP** - deteccion de intencion sobre el mensaje de texto de la
   clienta (TF-IDF + SVM, Avance 2: 86.5% de accuracy).
2. **Vision por computadora** - clasificador de tipo de piel a partir de
   una foto (ResNet50 con transfer learning, reentrenado en este Proyecto
   Final con el dataset completo y un umbral de confianza).
3. **Agente inteligente** - une las dos piezas anteriores con una regla de
   seguridad fija, memoria de la conversacion y un objetivo que decide
   cuando responder directo y cuando pedir confirmacion (ver seccion 4).
4. **Aplicacion web desplegada** - todo lo anterior servido como un
   frontend (Streamlit) que habla por HTTP con un backend REST (Flask),
   con una URL publica real.

La figura siguiente resume como se conectan estas piezas (ver
`graficas/arquitectura.png`):

![Arquitectura del sistema](graficas/arquitectura.png)

Dos decisiones de diseno de esta capa de integracion vale la pena explicar:

- **Streamlit nunca importa los modelos directamente.** Seguimos el patron
  del curso (`Clase7_Tema14_Despliegue_ResNet50`): los modelos se cargan
  UNA sola vez dentro de `logica_ia.py`/`api.py`, y `app.py` solo le habla
  a esa API por HTTP (`requests`). Esto evita cargar el modelo de imagen
  (90 MB en memoria) una vez por cada usuario conectado.
- **Un solo proceso para dos servicios.** Streamlit Community Cloud (la
  plataforma de despliegue gratuita que ofrece la instruccion del
  proyecto) solo corre un proceso por aplicacion. Por eso `app.py` levanta
  la API de Flask en un hilo de fondo la primera vez que arranca
  (`_iniciar_api_en_hilo_de_fondo`, decorado con `st.cache_resource` para
  que esto pase una sola vez por proceso, no una vez por usuario). En un
  entorno de desarrollo con dos terminales (como se uso para probar esto
  antes de desplegar), se puede fijar `API_URL` para hablarle a una API
  que ya corre aparte.

---

## 4. Diseno de la arquitectura del agente inteligente

### 4.1 De donde sale esta arquitectura

La diapositiva del profesor en Tema 11 conecta directamente la teoria de
agentes con nuestro propio proyecto: *"Lo usamos en el proyecto: el chatbot
del Avance 1 con reglas por palabras clave es un agente reactivo. El
clasificador de intenciones del Avance 2 lo vuelve mas flexible."* El
Proyecto Final retoma exactamente esa idea y la completa: convierte esas
piezas sueltas (una regla fija + dos clasificadores entrenados) en **un
agente con ciclo explicito**, memoria de sesion y un objetivo que decide
cuando actuar y cuando abstenerse. El patron de codigo es el mismo que
`AgenteConObjetivos` de `Tema12_Agente_Recomendador.ipynb`: un agente con
memoria (`AgenteConMemoria`) al que se le agrega una restriccion de
decision (ahi, el presupuesto; aqui, el umbral de confianza).

### 4.2 Arquitectura elegida: HIBRIDA

La instruccion 2 del Proyecto Final pide elegir y justificar entre
Reactivo, Deliberativo o Hibrido. Se eligio **Hibrida**, con dos capas:

**Capa reactiva (`_capa_reactiva`, en `agente.py`).** Es la regla
`alerta_seguridad`, exactamente la misma desde el Avance 1, sin cambios.
Revisa si el mensaje de la clienta contiene una palabra asociada a una
reaccion en la piel (irritacion, ardor, alergia, etc.) y, si la encuentra,
responde de inmediato y canaliza a una persona del equipo, sin pasar por
ningun clasificador. Es la eleccion correcta aqui porque un agente
reactivo es rapido y predecible (condicion -> accion fija), y una decision
de seguridad no debe depender de un modelo estadistico que puede
equivocarse.

**Capa deliberativa, basada en objetivos (`_decidir`, `_decidir_rutina`,
clase `AgenteSeoulGlow`).** Cuando no hay alerta de seguridad, el agente
SI planea: combina la intencion detectada (clasificador de texto), las
entidades extraidas, la prediccion de imagen (si hay foto) y la memoria de
la sesion para decidir la siguiente accion. A diferencia de la capa
reactiva, aqui el agente puede llegar a la MISMA pregunta por DOS caminos
distintos (una foto de baja confianza, o simplemente no haber mencionado
el tipo de piel todavia), lo que requiere razonar sobre el estado, no solo
reaccionar a una palabra clave.

El objetivo (`self.objetivo`) que gobierna esta capa es:

> "Identificar el tipo de piel de la clienta y darle la rutina correcta,
> sin actuar nunca sobre una prediccion (de texto o de foto) en la que el
> modelo no confia; en ese caso, preguntar en vez de adivinar."

Esto es lo que convierte el umbral de confianza que pidio el profesor (ver
seccion de resultados) en parte del RAZONAMIENTO del agente y no solo en
un numero decorativo: si la confianza de la prediccion de imagen cae por
debajo del umbral, la accion que escoge el agente es `pedir_confirmacion`
en vez de `responder`, igual que `AgenteConObjetivos` descartaba
candidatos fuera de presupuesto en vez de recomendarlos de todas formas.

### 4.3 Formalismo del curso aplicado

El curso formaliza una accion como `a_t = pi(o_t, m_t, g)`. En este
proyecto:

| Simbolo | En Seoul Glow |
|---|---|
| `o_t` (observacion) | lo que regresa `percibir()`: el mensaje, si hay alerta, la intencion y su confianza, las entidades, y la prediccion de imagen si se adjunto una foto |
| `m_t` (memoria) | `self.memoria`: todos los turnos anteriores de ESTA sesion (que tipo de piel ya se confirmo, que se respondio antes) |
| `g` (objetivo) | `self.objetivo`: nunca actuar con baja confianza sobre el tipo de piel |
| `a_t` (accion) | lo que regresa `actuar()`: `responder`, `pedir_confirmacion` o `escalar_seguridad` |

### 4.4 Las 8 caracteristicas de un agente inteligente, aplicadas

| Caracteristica | Donde vive en el codigo |
|---|---|
| Autonomia | `actuar()` decide la respuesta completa sin aprobacion paso a paso de un humano |
| Percepcion | `percibir()` interpreta texto y, si hay, una foto |
| Razonamiento | `_decidir()` combina intencion + entidades + confianza antes de responder |
| Planeacion | elige entre tres acciones (`responder` / `pedir_confirmacion` / `escalar_seguridad`) segun el estado, no una receta fija |
| Memoria | `self.memoria` + `_tipo_piel_recordado()`: no vuelve a preguntar algo que la clienta ya dijo en esta sesion |
| Uso de herramientas | llama al clasificador de texto (TF-IDF + SVM) y al de imagen (ResNet50) como herramientas, no reimplementa esa logica |
| Adaptabilidad | la deteccion de intencion y de tipo de piel usan modelos entrenados, no solo diccionarios fijos (salvo la regla de seguridad, deliberadamente) |
| Sociabilidad | dialoga en lenguaje natural y explica su propio razonamiento (`explicar()`) |

### 4.5 Por que no Reactivo puro ni Deliberativo puro

Un agente puramente **reactivo** (solo reglas, como el Avance 1) no puede
usar la memoria de la sesion ni decidir pedir confirmacion cuando la
confianza es baja: una regla fija no "sabe" que tan segura esta una
prediccion, solo que la hubo. Un agente puramente **deliberativo** (que
planee TODO, incluyendo la seguridad) seria mas lento y, mas grave,
dejaria la decision de seguridad en manos de un modelo que puede fallar.
La combinacion hibrida usa cada arquitectura donde es mas fuerte: reglas
fijas donde el costo de un error es alto y la logica es simple (seguridad),
planeacion con memoria donde el problema realmente lo necesita
(recomendar la rutina correcta con evidencia parcial y a veces
contradictoria).

---

## 5. Analisis de implicaciones eticas

Se aplica el marco visto en clase (Tema 12.4, inspirado en el NIST AI Risk
Management Framework): un ciclo de seis etapas que no termina una vez que el
modelo "funciona", sino que se repite. Cada etapa se aplica especificamente
a Seoul Glow, no de forma generica.

### 5.1 Contexto de uso

Seoul Glow es una tienda en linea de skincare coreano. El asistente ayuda a
clientas a identificar su tipo de piel (por texto o por foto) y les
recomienda una rutina y productos. Es un caso de **riesgo bajo-medio**: no
es una herramienta de diagnostico medico ni reemplaza a un dermatologo,
pero si toca un tema sensible (la piel de una persona) y puede darse el
caso de una clienta con una reaccion adversa real. Por eso el diseno fija
un limite explicito desde el inicio (ya desde el Avance 1): el sistema
**nunca** diagnostica una condicion dermatologica ni decide sobre una
reaccion en la piel; solo recomienda rutinas y canaliza lo demas a una
persona.

### 5.2 Gobernanza de datos

- **Imagenes:** el dataset de entrenamiento ("Oily, Dry and Normal Skin
  Types Dataset", Kaggle) es publico y no contiene fotos de clientas reales
  de Seoul Glow. Las fotos que una clienta sube durante una conversacion
  real se usan solo para esa prediccion puntual: `api.py` borra el archivo
  del servidor inmediatamente despues de cada prediccion (ver el bloque
  `finally` en los endpoints `/chat` y `/predict-image`), y no se guardan
  ni se reutilizan para reentrenar el modelo sin consentimiento explicito.
- **Texto:** las conversaciones tampoco se usan para reentrenar de forma
  automatica.
- **Sesgo conocido y declarado:** el dataset esta desbalanceado entre
  clases (dry: 652, normal: 1104, oily: 1000 imagenes de entrenamiento,
  una razon de 1.7x entre la clase mas chica y la mas grande). Durante el
  desarrollo de este Proyecto Final se **intento** compensar ese
  desbalance con pesos de clase (`class_weight` balanceado), pero la
  version final del modelo **no los usa**: en la practica, con el dataset
  completo, sobre-corregian mas de lo que ayudaban (ver seccion 6.2). El
  desbalance sigue presente en los datos y es una limitacion real, no
  resuelta, que se declara aqui en vez de ocultarla; la matriz de
  confusion (seccion 6.2) muestra que el modelo efectivamente tiende a
  favorecer la clase mayoritaria ("normal"). Mas alla del desbalance entre
  estas tres clases, un dataset de Kaggle de este tamano casi seguro
  tampoco representa toda la diversidad real de tonos de piel, edad e
  iluminacion que tienen las clientas de Seoul Glow.

### 5.3 Diseno del modelo

Dos decisiones de diseno estan pensadas explicitamente para ser
responsables, no solo para mejorar una metrica:

1. **La capa reactiva de seguridad nunca se le delega a un modelo
   estadistico.** `detectar_alerta()` es una regla fija por palabras clave,
   sin cambios desde el Avance 1. Un falso negativo de un clasificador
   entrenado en una reaccion adversa tendria consecuencias reales; una
   regla fija y auditable es mas apropiada ahi que un modelo que puede
   fallar de forma impredecible.
2. **El umbral de confianza (agregado en este Proyecto Final, pedido
   explicitamente por el profesor) hace que el agente sepa cuando no
   sabe.** En vez de forzar siempre una respuesta, cuando la confianza del
   clasificador de imagen cae por debajo del umbral, el agente pide
   confirmacion a la clienta en vez de actuar sobre una prediccion poco
   confiable (ver `agente.py`, `_decidir_rutina`).

### 5.4 Supervision humana

- La ruta de alerta de seguridad explicitamente canaliza a "una persona del
  equipo" y aclara que "esto no sustituye una valoracion con un
  dermatologo" (mensaje literal en `intenciones.py`, sin cambios desde el
  Avance 1). Este es el punto de supervision humana obligatoria del
  sistema.
- El umbral de confianza en imagen agrega una segunda forma de supervision,
  mas ligera: cuando el modelo no esta seguro, regresa el control a la
  propia clienta en vez de decidir solo. Es importante ser honestos en que
  esto no reemplaza la supervision de un profesional en casos que lo
  ameriten; solo evita que el sistema actue con falsa seguridad sobre una
  prediccion debil.

### 5.5 Monitoreo continuo

El endpoint `/metrics` expone en vivo: numero de solicitudes, tasa de
error, latencia promedio y p95, y confianza promedio de las predicciones.
Cada interaccion tambien se registra en un archivo de log
(`seoul_glow.log`) con la intencion detectada, la capa que respondio
(reactiva o deliberativa) y si hubo imagen involucrada. Esto permite
revisar despues que paso, sin depender de que alguien haya estado viendo
la pantalla en el momento. En un escenario real de produccion, valdria la
pena revisar periodicamente que proporcion de interacciones cae en
"pedir_confirmacion": si esa proporcion sube mucho, es una senal de que el
modelo de imagen necesita reentrenarse con mas datos, no solo de que el
umbral este mal calibrado.

### 5.6 Explicabilidad (Grad-CAM)

Siguiendo Tema 10.4, se genero Grad-CAM para el clasificador de imagen
final: un mapa de calor que muestra en que region de la foto se fijo el
modelo para decidir su prediccion. Limitacion declarada a proposito: como
las fotos de entrada son de 96x96 (para controlar el costo de computo,
solo CPU disponible), el mapa de activaciones de la ultima convolucion de
ResNet50 es de apenas 3x3 pixeles; es una explicacion real, pero de muy
baja resolucion (mismo problema que discute el notebook del curso para
CIFAR-10 a 8x8).

Aun con esa resolucion baja, el patron que aparece en los tres ejemplos
revisados (uno por clase, del conjunto de prueba) es consistente y es una
senal de alerta legitima, no solo teorica:

![Grad-CAM dry](graficas/grad_cam_dry.png)
![Grad-CAM normal](graficas/grad_cam_normal.png)
![Grad-CAM oily](graficas/grad_cam_oily.png)

En los dos primeros casos (etiqueta real "dry" y "normal"), el mapa de
calor se concentra casi todo en los bordes de la imagen (el fondo, la
barra negra de letterbox, la pared) y deja fria justo la zona del rostro,
que es la que en teoria deberia importar. En el tercer caso (etiqueta real
"oily", el unico de los tres que el modelo clasifico correctamente), el
calor se concentra en el cuello, el pecho y la mano, no en la frente ni
las mejillas (las zonas donde clinicamente se nota mas la piel grasa).
Esto es evidencia concreta, no solo sospecha, de que el modelo puede estar
aprendiendo pistas visuales de fondo, encuadre o contexto en vez de
textura de piel real. Refuerza, con datos y no solo con principio, por que
no se debe confiar en una prediccion de baja confianza sin pedir
confirmacion, y es tambien una pista util para una futura version: un
paso de recorte de rostro (face crop) antes de clasificar probablemente
ayudaria mas que simplemente subir el umbral.

### 5.7 Mejora responsable

- Las metricas de este documento son las que de verdad se obtuvieron al
  entrenar y probar el sistema (seccion 6), sin redondear para arriba ni
  omitir lo que salio mal en el camino (incluidos dos intentos de
  reentrenamiento que no funcionaron antes del que si), siguiendo la misma
  politica de honestidad que el profesor reconocio explicitamente en la
  retroalimentacion del Avance 2.
- Mejora futura concreta: conseguir un dataset de imagenes mas grande y mas
  diverso (tonos de piel, edades, condiciones de iluminacion), y probar un
  recorte de rostro antes de clasificar (ver seccion 5.6), antes de subir
  el umbral de confianza o confiar mas en el modelo.
- Cualquier reentrenamiento futuro con fotos reales de clientas (en vez del
  dataset publico de Kaggle) requeriria su consentimiento explicito para
  usar su imagen con ese fin, separado del consentimiento para recibir una
  recomendacion puntual.

---

## 6. Resultados

### 6.1 Clasificador de intencion (NLP, sin cambios respecto al Avance 2)

El profesor no pidio cambios aqui, asi que se reporta el mismo resultado
ya calificado (97/100 en el Avance 2), verificado de nuevo directamente
contra `entrega/datos/metricas_clasificador_texto.csv`:

| Modelo | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| SVM (kernel lineal) | 86.54% | 89.17% | 87.08% | 86.39% |
| Naive Bayes | 76.92% | 68.81% | 76.15% | 71.68% |

El SVM es el modelo en produccion (`modelos/clasificador_intencion_svm.joblib`).

### 6.2 Clasificador de imagen (vision por computadora, RE-ENTRENADO en este Proyecto Final)

**Linea base (Avance 2, submuestra de 220 imagenes por clase, 14+7
epocas):** 41.04% de accuracy, 39.27% precision-macro, 39.96%
recall-macro, 39.24% f1-macro en el conjunto de prueba. El profesor marco
esto explicitamente como insuficiente.

**Resultado final (Proyecto Final, dataset completo, 2,756 imagenes de
entrenamiento):**

| Metrica | Valor |
|---|---|
| Accuracy | **44.03%** |
| Precision (macro) | 41.12% |
| Recall (macro) | 41.11% |
| F1 (macro) | 40.96% |

Por clase, en el conjunto de prueba (134 imagenes):

| Clase | Precision | Recall | F1 | Soporte |
|---|---|---|---|---|
| dry (seca) | 32.1% | 25.7% | 28.6% | 35 |
| normal | 54.8% | 57.6% | 56.2% | 59 |
| oily (grasa) | 36.4% | 40.0% | 38.1% | 40 |

Es una mejora real pero modesta sobre la linea base (41.04% -> 44.03%), no
un salto dramatico, y se reporta asi de forma honesta. El detalle de como
se llego a este numero importa tanto como el numero mismo:

**Cambios aplicados respecto al Avance 2**, los tres pedidos explicitamente
por el profesor, mas dos ajustes propios diagnosticados durante el
desarrollo:

- Dataset de entrenamiento completo: 2,756 imagenes (antes 660, submuestra
  balanceada por restriccion de computo).
- Mas epocas, con EarlyStopping real (nunca un numero fijo forzado) y
  restauracion de los mejores pesos vistos.
- Umbral de confianza (0.60): cuando la probabilidad maxima del modelo
  cae debajo de ese valor, la prediccion se marca como "incierta" y el
  agente pide confirmacion en vez de usarla (ver seccion 4 y 6.3).
- *(Ajuste propio 1, intento 2 de 3):* se quito el `class_weight`
  balanceado que si se uso en el primer intento con el dataset completo,
  porque con el desbalance real (1.7x entre la clase mas chica y la mas
  grande) sobre-corregia mas de lo que ayudaba; se redujo el dropout de
  0.4 a 0.25 porque el modelo estaba sub-ajustado (train accuracy bajo),
  no sobre-ajustado. Este intento quedo empatado con la linea base
  (41.04%), no peor, pero tampoco mejor todavia.
- *(Ajuste propio 2, intento 3 de 3, el que produjo el resultado final):*
  se detecto que el entrenamiento en dos fases (fase 1 con el ResNet50
  base congelado, fase 2 de fine-tuning con sus ultimas 15 capas
  descongeladas) tenia un defecto estructural: `EarlyStopping` con
  `restore_best_weights=True` solo compara epocas DENTRO de cada fase por
  separado, asi que no habia ninguna garantia de que el fine-tuning de la
  fase 2 terminara mejor que como ya estaba la fase 1. Y en la practica,
  en las tres corridas, la fase 2 **siempre** termino peor: en esta corrida
  final, la fase 1 termino con `val_loss` = 1.2946, y la fase 2 (fine-tuning)
  nunca bajo de 1.3190 en sus 8 epocas antes de activarse su propio
  EarlyStopping. El fix fue explicito: guardar los pesos al final de la
  fase 1, evaluar ambas fases por separado, y quedarse con la que
  realmente tenga mejor `val_loss`, no asumir que fine-tuning siempre
  ayuda. La grafica siguiente muestra exactamente por que esto importaba
  (fase 2, en naranja, subiendo en vez de bajar):

![Curva de val_loss, fases 1 y 2](graficas/curva_val_loss_imagen_v2.png)

En esta corrida se conservo el modelo de la fase 1. Sin este ajuste, el
resultado final hubiera sido el de la fase 2 (peor), simplemente porque
era "lo ultimo que se entreno", no porque fuera lo mejor.

**Experimento adicional: recorte de rostro antes de clasificar.** La
seccion 5.6 (Grad-CAM) muestra evidencia concreta de que el modelo a veces
se fija en el fondo, la ropa o el encuadre en vez de la piel. Para probar
esa hipotesis de forma directa, no solo mencionarla, se preproceso todo el
dataset (train/valid/test, 3,152 imagenes) con deteccion de rostro
(Haar Cascade de OpenCV, frontal y de perfil, probando las 4 rotaciones de
cada foto porque varias imagenes del dataset vienen giradas) y se recorto
cada foto a la zona del rostro antes de reentrenar con la misma
arquitectura y los mismos hiperparametros. Se detecto un rostro en 92.8%
de las imagenes (2,926/3,152); en el resto se conservo la imagen original
sin recortar, en vez de forzar un recorte inventado.

El resultado honesto: 44.8% de accuracy en el conjunto de prueba (60/134),
contra 44.03% (59/134) del modelo sin recorte. Es decir, **una imagen de
diferencia sobre 134**, dentro del margen de ruido de un conjunto de
prueba de este tamano, no una mejora real y atribuible al cambio. El
desglose por clase ademas muestra un cambio de donde estan los errores, no
una mejora pareja: "dry" empeoro (recall de 25.7% a 17.1%) mientras que el
umbral de confianza se mantuvo con una separacion similar (51.6% de
accuracy en predicciones seguras, contra 49.2% del modelo sin recorte).

**Decision tomada, y por que:** se conserva en produccion el modelo SIN
recorte de rostro (el ya reportado arriba, 44.03%). Agregar el recorte de
rostro significaria sumar una dependencia nueva (OpenCV) y mas pasos de
preprocesamiento al servicio ya desplegado, por una diferencia de
resultado que no se puede distinguir de ruido estadistico; el riesgo de
despliegue que agrega no se justifica con la evidencia que hay. Lo que si
deja este experimento es una pista concreta para trabajo futuro con mas
tiempo: probar un detector de rostro aprendido (no Haar Cascade, que da
falsos positivos notorios con el cascade de perfil) podria separar mejor
la senal real.

La matriz de confusion confirma el sesgo hacia la clase mayoritaria ya
declarado en la seccion 5.2 (el modelo predice "normal" con mas frecuencia
de la que deberia):

![Matriz de confusion](graficas/matriz_confusion_imagen_v2.png)

### 6.3 Barrido del umbral de confianza

Siguiendo Tema 10.1 ("el umbral cambia las metricas"), se evaluaron varios
valores de umbral sobre el conjunto de prueba, no solo el 0.60 elegido
para produccion, para ver el intercambio real entre cobertura (que tan
seguido el agente responde directo) y confiabilidad (que tan correcta es
esa respuesta directa). Resultado real, de
`datos/barrido_umbral_confianza.csv`:

| Umbral | % respondido directo | Predicciones directas | Accuracy en directas | % pide confirmacion |
|---|---|---|---|---|
| 0.40 | 97.0% | 130/134 | 44.6% | 3.0% |
| 0.45 | 89.6% | 120/134 | 43.3% | 10.4% |
| 0.50 | 77.6% | 104/134 | 44.2% | 22.4% |
| 0.55 | 60.4% | 81/134 | 48.1% | 39.6% |
| **0.60 (produccion)** | **45.5%** | **61/134** | **49.2%** | **54.5%** |
| 0.65 | 38.8% | 52/134 | 51.9% | 61.2% |
| 0.70 | 29.9% | 40/134 | 52.5% | 70.1% |
| 0.75 | 20.9% | 28/134 | 46.4% | 79.1% |

El histograma de confianza, separando predicciones correctas e incorrectas,
ilustra el mismo fenomeno de forma visual:

![Histograma de confianza](graficas/histograma_confianza_imagen_v2.png)

La tendencia es clara entre 0.40 y 0.70: a mayor umbral, menos cobertura
pero mas confiabilidad en lo que si se responde directo (de 44.6% a un
maximo de 52.5% de accuracy). La caida en 0.75 (46.4%) es consistente con
ruido estadistico de una muestra chica en ese punto (solo 28 imagenes),
no con una reversion real de la tendencia. Se eligio **0.60** para
produccion porque da un balance razonable: casi la mitad de las clientas
(45.5%) recibe respuesta directa, y ese grupo es notablemente mas confiable
(49.2%) que el grupo que queda sin responder directo (39.7% si se
aceptaran sin confirmar, seccion 6.2). El profesor pidio el mecanismo del
umbral sin fijar un valor exacto; este barrido es la evidencia de que 0.60
no se eligio arbitrariamente.

---

## 7. Despliegue

### 7.1 Por que Streamlit Community Cloud (y no Cloudflare Tunnel) para la URL publica final

El material del curso (Tema 13/14) describe Cloudflare Tunnel como
*"ideal para demostraciones: la URL cambia cada vez y muere cuando se
apaga [el proceso]. Para produccion se usa una plataforma."* Confirma
tambien, de forma practica: se intento usar Cloudflare Tunnel desde el
entorno de desarrollo de este proyecto para una vista previa en vivo antes
del despliegue real, y `trycloudflare.com` esta bloqueado por la politica
de red de ese entorno (no es una limitacion del proyecto, sino del
sandbox usado para desarrollar). Esto no cambia la decision de fondo: de
todas formas la URL de Cloudflare Tunnel no es la indicada para el
entregable final porque no es persistente. La URL publica que se entrega
es la de **Streamlit Community Cloud**, que si queda fija mientras la app
siga desplegada.

### 7.2 Como esta armado el despliegue de un solo proceso

Streamlit Community Cloud corre un solo proceso por aplicacion. `app.py`
levanta la API de Flask en un hilo de fondo la primera vez que arranca
(ver seccion 3), asi que un solo despliegue sirve tanto el frontend como
el backend.

### 7.3 El modelo de imagen y el limite de tamanio de GitHub

El archivo del modelo de imagen entrenado pesa aproximadamente 133 MB,
arriba del limite de 100 MB de un push normal de git. Se resuelve
subiendolo como archivo adjunto de un GitHub Release (hasta 2 GB por
archivo, sin necesidad de Git LFS) y descargandolo automaticamente la
primera vez que el servicio arranca sin el archivo local
(`inferencia_imagen.py`, funcion `_descargar_modelo`). Se probo el
mecanismo de descarga end-to-end contra un archivo real (no solo se
escribio el codigo y se asumio que funcionaria).

Un detalle adicional de despliegue, encontrado y corregido durante el
desarrollo: Streamlit Community Cloud por defecto puede asignar una
version de Python (3.14 al momento de este proyecto) que rompe tanto a
Streamlit como a TensorFlow, y **no respeta** un archivo `runtime.txt` o
`.python-version` para fijar la version. La correccion no es de codigo
sino de configuracion manual al desplegar: en el dialogo "Advanced
settings" de Streamlit Community Cloud hay que elegir explicitamente
Python 3.11 o 3.12 antes de desplegar (instrucciones exactas en
`README.md`).

### 7.4 URL publica

**URL publica:** https://seoul-glow-chatbot-pt2mxgnhbjhfgb2aixgwsq.streamlit.app

Desplegada en Streamlit Community Cloud (Python 3.11, main file path
`codigo/app.py`), con el modelo de imagen distribuido aparte como
asset del GitHub Release (tag `modelo-imagen-v2`) descrito en 7.3.

**Un bug real encontrado solo al desplegar de verdad (no en el sandbox
de desarrollo):** `app.py` levanta la API de Flask en un hilo de fondo
y espera una respuesta rapida de `/health` antes de continuar. En este
sandbox esa espera siempre fue casi instantanea porque el modelo ya
estaba guardado en disco desde el entrenamiento. En un despliegue
limpio, donde el modelo todavia no existe en el servidor, esa misma
llamada a `/health` dispara la descarga del modelo (~133 MB) dentro del
mismo request, tardando mucho mas de lo que el codigo esperaba; la
conexion si se establecia (no era un error de conexion), asi que el
`ReadTimeout` no quedaba atrapado y tronaba toda la app. Se diagnostico
con el traceback real que entrega Streamlit Cloud, se reprodujo el caso
con un servidor Flask minimo antes de tocar el codigo de produccion
(confirmando que la version anterior si fallaba y la corregida ya no),
y se corrigio el margen de espera y el tipo de excepcion atrapada en
`app.py`.

**Verificacion real contra el despliegue ya corregido:** se subio una
foto por el chat (en produccion, no en local) y fue clasificada como
piel grasa con 93% de confianza; por estar arriba del umbral de 60%, el
agente entrego la rutina directamente sin pedir confirmacion, mostrando
el razonamiento de la capa deliberativa en el expander correspondiente,
tal como se diseño.

---

## 8. Pruebas funcionales y evidencia

Todas las pruebas de esta seccion se corrieron de verdad contra el
sistema (API real, modelo final, respuestas reales), nunca se redactaron
a mano.

### 8.1 API REST (`api.py`)

Se probaron los 5 endpoints con una bateria real de peticiones HTTP
(`curl`): `/health`, `/metrics`, `/nueva-sesion`, `/chat` y
`/predict-image`, incluyendo casos de error (falta `session_id`, falta
`mensaje`, formato de imagen no permitido) y casos felices (texto solo,
texto + foto, flujo multi-turno). Se encontro y corrigio un error real
durante esta prueba: pedir `/chat` sin `session_id` regresaba HTTP 415 en
vez de 400, porque el codigo usaba `request.json` (que lanza una
excepcion si el request no es JSON puro, como cuando se manda una imagen)
en vez de `request.get_json(silent=True)`. Corregido y re-verificado,
incluyendo despues de que el modelo de imagen final quedo listo (ver
8.4).

### 8.2 Frontend (`app.py`)

Se probo con `streamlit.testing.v1.AppTest`, que corre el script completo
de Streamlit sin necesidad de un navegador: confirma que la app arranca
sin excepciones, que el hilo de fondo con la API de Flask arranca
correctamente dentro del mismo proceso (critico para Streamlit Community
Cloud, que solo da un proceso), y que un mensaje de chat real produce la
respuesta correcta del agente, incluyendo la capa reactiva de seguridad
(un mensaje de alerta real, mandado a traves de la interfaz simulada,
produce la respuesta de seguridad completa sin pasar por el
clasificador). Esta prueba se repitio contra el modelo de imagen final,
no solo contra una version preliminar.

### 8.3 Agente hibrido (`agente.py`)

Casos probados de verdad (no hipoteticos): saludo, rutina detectada por
texto, reutilizacion de la memoria de sesion (no vuelve a preguntar el
tipo de piel ya dado), capa reactiva de seguridad (interrumpe y escala,
sin pasar por el clasificador), aislamiento de memoria entre dos sesiones
distintas.

### 8.4 Clasificador de imagen end-to-end

Con el modelo final ya entrenado, se corrio la bateria completa a traves
de la API real (no solo la funcion de inferencia por separado), con fotos
reales del conjunto de PRUEBA (nunca vistas en entrenamiento):

**Caso 1: foto de baja confianza (el camino que pidio el profesor).**
Sesion nueva, mensaje "Hola, que rutina me recomiendan?" + una foto cuya
confianza quedo en 52% (debajo del umbral):

> *"Tu foto no fue del todo clara para mi (confianza 52%, mas probable:
> normal). Para no darte una rutina equivocada, prefiero confirmar
> contigo: dirias que tu piel es grasa, seca, mixta, sensible, normal o
> con tendencia a acne?"*
> (`accion: "pedir_confirmacion"`, `capa_usada: "deliberativa"`)

En la MISMA sesion, la clienta responde por texto "Tengo piel seca": el
agente usa esa respuesta (no la foto, que ya se descarto por no
confiable) y entrega la rutina de piel seca. Un tercer mensaje, sin foto
y sin volver a mencionar el tipo de piel ("Y cual era mi rutina otra
vez?"), confirma que el agente reutiliza lo que la clienta ya dijo antes
en esta sesion (`razon: "Tipo de piel reutilizado de la memoria de esta
sesion (no se volvio a preguntar)."`), en vez de preguntar de nuevo o
inventar una respuesta.

**Caso 2: foto de alta confianza.** Sesion nueva, mensaje generico + una
foto cuya confianza quedo en 70% (arriba del umbral): el agente usa la
foto directamente, sin preguntar nada (`razon: "Prediccion de imagen
'grasa' con confianza 70%, >= umbral (60%); se actua sobre ella."`), y da
la rutina de piel grasa. El endpoint `/predict-image` (usado en la
pestana de "solo clasificar", sin pasar por el chat) devuelve exactamente
la misma prediccion y confianza para la misma foto, confirmando que
ambos caminos usan la misma logica de inferencia.

**Caso 3: alerta de seguridad, para confirmar que no se cruza con lo
anterior.** En una sesion nueva, el mensaje "Se me irrito mucho la piel
con el tonico, me arde" dispara la capa reactiva de inmediato
(`capa_usada: "reactiva"`), y un mensaje siguiente en la MISMA sesion
pidiendo rutina para "piel mixta" se resuelve normal por la capa
deliberativa, confirmando que la alerta no deja residuos que afecten
turnos futuros.

Nota sobre esta evidencia: los casos 1 a 3 son evidencia real de
consola/API (peticiones y respuestas capturadas tal cual las devolvio el
sistema), capturada antes de tener ya el despliegue final en vivo. Una
vez desplegado, se repitio el caso de alta confianza directamente contra
la interfaz web real (no solo contra la API):

![Captura real de la interfaz desplegada](graficas/captura_app_desplegada.png)

Captura real de la interfaz ya desplegada en Streamlit Community Cloud:
foto subida, prediccion "grasa" con 93% de confianza, arriba del umbral
de 60%.

---

## 9. Validacion tecnica: desempeno, escalabilidad, mantenibilidad e implicaciones eticas

Esta seccion conecta explicitamente los cuatro aspectos de validacion
tecnica con los resultados y evidencias ya obtenidos en las secciones
anteriores, en vez de repetirlos sin conectarlos.

### 9.1 Desempeno

- NLP: 86.54% de accuracy (SVM, seccion 6.1), sin degradacion respecto al
  Avance 2.
- Vision: 41.04% a 44.03% de accuracy tras reentrenar con el dataset
  completo (seccion 6.2). El barrido de umbral (seccion 6.3) muestra que,
  en el punto de operacion elegido (0.60), lo que el agente responde
  directo es correcto el 49.2% de las veces, notablemente mas que el
  39.7% que se obtendria si nunca se confirmara.
- Desempeno bajo condiciones reales de arranque, no solo en pruebas
  aisladas: el bug de ReadTimeout (seccion 7.4) es evidencia real. En un
  despliegue limpio, la primera llamada a `/health` dispara la descarga
  del modelo (~133MB) de forma sincrona, y el timeout original de 1
  segundo por intento no alcanzaba a cubrir ese caso, tronando la app
  completa. El problema se reprodujo con un servidor de prueba minimo
  antes de tocar el codigo de produccion, y se corrigio ampliando el
  timeout por intento a 180 segundos.

### 9.2 Escalabilidad

- La arquitectura actual corre en un solo proceso (seccion 7.2):
  Streamlit Community Cloud, en su capa gratuita, levanta un unico
  proceso por aplicacion, y dentro de ese proceso `app.py` arranca la API
  de Flask en un hilo de fondo. Esto funciona bien para una demo o un
  numero pequenio de clientas simultaneas, pero no escala indefinidamente:
  todas las peticiones compiten por el mismo proceso e hilo.
- Que cambiaria para escalar de verdad: separar la API de Flask en su
  propio servicio desplegado aparte (ya esta disenada como un servicio
  REST independiente, `logica_ia.py` no depende de Streamlit para nada),
  lo que permitiria escalarla horizontalmente sin tocar el frontend;
  agregar cache para fotos repetidas o mensajes frecuentes; y mover el
  modelo de imagen a un endpoint de inferencia administrado si el trafico
  creciera, en vez de cargarlo en el mismo proceso que sirve el frontend.
- La descarga del modelo desde el GitHub Release (seccion 7.3) ya es un
  primer paso en esa direccion: el modelo no vive en el repositorio de
  codigo, se obtiene aparte.

### 9.3 Mantenibilidad

- El codigo esta dividido por responsabilidad, no en un solo archivo (ver
  mapa de componentes, seccion 3.1): `intenciones.py` y
  `preprocesamiento.py` son la base de conocimiento y el preprocesamiento
  de texto, `chatbot_v2.py` y `clasificador_imagen_v2/v3.py` son los dos
  modelos entrenados, `agente.py` es la unica pieza que decide,
  `logica_ia.py` es el punto unico donde se cargan los modelos, y
  `api.py`/`app.py` son las dos capas de interfaz (REST y web). Esta
  separacion es la que permitio reentrenar solo el clasificador de imagen
  para este Proyecto Final sin tocar el resto del sistema.
- Las pruebas funcionales (seccion 8) se corrieron contra el sistema real
  (API, agente, clasificador end-to-end), no contra mocks, asi que
  detectan regresiones reales si algo se rompe al modificar un modulo.
- El README documenta el paso de despliegue que no es obvio (fijar Python
  3.11/3.12 manualmente en Streamlit Community Cloud, seccion 7.3), para
  que la proxima persona que despliegue esto no tenga que re-descubrir el
  mismo problema.

### 9.4 Implicaciones eticas

Este aspecto se desarrolla en su propia seccion completa (seccion 5:
contexto de uso, gobernanza de datos, diseno del modelo, supervision
humana, monitoreo continuo, explicabilidad con Grad-CAM, y mejora
responsable), en vez de resumirse de nuevo aqui para no duplicar
contenido.

---

## 10. Conclusiones y trabajo futuro

Este proyecto integro, en una sola aplicacion web desplegada, las tres
piezas construidas a lo largo del curso: deteccion de intencion por texto
(86.5% de accuracy, sin cambios porque ya funcionaba bien), clasificacion
de tipo de piel por imagen (reentrenada con el dataset completo y un
umbral de confianza, de 41.04% a 44.03% de accuracy, ver seccion 6), y un
agente inteligente hibrido que decide, con memoria y un objetivo
explicito, cuando responder directo y cuando pedir confirmacion.

**Lo mas importante que deja este proyecto no es un numero de accuracy,
es un principio de diseno:** un sistema de IA que toca algo tan personal
como la piel de una clienta debe poder decir "no estoy segura" en vez de
inventar una respuesta con falsa confianza. Eso es lo que hace el umbral
de confianza dentro del agente (seccion 6.3: 49.2% de accuracy en lo que
responde directo, contra 39.7% en lo que hubiera respondido sin
confirmar), y es la misma logica, aplicada antes, en la regla de
seguridad que nunca se delego a un modelo.

**Trabajo futuro concreto:**
- Conseguir un dataset de imagenes mas grande y mas diverso (tonos de
  piel, edades, condiciones de iluminacion) antes de confiar mas en el
  clasificador visual o subir el umbral.
- Agregar un paso de deteccion/recorte de rostro antes de clasificar: la
  evidencia de Grad-CAM (seccion 5.6) sugiere que el modelo a veces usa
  fondo o encuadre en vez de piel real, y esto probablemente ayudaria mas
  que solo mas datos o mas epocas.
- Explorar LIME o SHAP (Tema 10.4) para contrastar con Grad-CAM en casos
  dudosos especificos, ahora que ya existe la infraestructura de
  explicabilidad.
- Revisar periodicamente, con datos reales de uso (`/metrics` y
  `seoul_glow.log`), que proporcion de interacciones termina en
  "pedir_confirmacion", como senal temprana de que el modelo necesita
  reentrenarse.
