"""
agente.py

Agente inteligente de Seoul Glow para el Proyecto Final, construido sobre
la teoria de agentes de Tema 11 y el patron de AgenteConObjetivos de
Tema12_Agente_Recomendador.ipynb.

Cita textual de la diapositiva del profesor que conecta la teoria con nuestro
propio proyecto (Tema 11): "Lo usamos en el proyecto: el chatbot del
Avance 1 con reglas por palabras clave es un agente reactivo. El
clasificador de intenciones del Avance 2 lo vuelve mas flexible." Este
modulo es el siguiente paso de esa misma linea: convierte esas piezas
sueltas (reglas + clasificadores) en UN agente con ciclo explicito
Percibir -> Interpretar -> Decidir -> Actuar -> Retroalimentar, memoria de
sesion y un objetivo que gobierna cuando actua y cuando se abstiene.

Arquitectura: HIBRIDA (la que pide explicitamente la instruccion 2 del
Proyecto Final), con dos capas:

  1. Capa REACTIVA (alerta_seguridad): regla fija condicion->accion,
     EXACTAMENTE la misma que en el Avance 1/2, sin tocar. Se revisa
     primero y nunca se reemplaza por un modelo estadistico: un falso
     negativo aqui tiene consecuencias reales para la piel de una clienta.
     Caracteristicas de agente reactivo (Tema 11): rapida, sin planeacion,
     sin memoria, apropiada para "control de sensores" (aqui, deteccion de
     una reaccion adversa).

  2. Capa DELIBERATIVA, basada en objetivos (clase AgenteSeoulGlow de
     abajo, misma familia que AgenteConObjetivos): usa un modelo del
     "mundo" (las intenciones, entidades y modelos entrenados), PLANEA la
     siguiente accion en vez de solo reaccionar, y tiene memoria de la
     sesion (self.memoria). El objetivo que gobierna la planeacion es:
     "nunca actuar sobre una prediccion de tipo de piel en la que el
     modelo no confia, sin antes confirmar con la clienta". Esto es lo
     que pidio el profesor ("agrega un umbral de confianza para que el
     asistente pida confirmacion cuando no este seguro"), aqui expresado
     como una restriccion de decision, igual que AgenteConObjetivos usaba
     el presupuesto como restriccion para descartar candidatos.

Formalismo del curso: a_t = pi(o_t, m_t, g)
  o_t -> lo que regresa percibir() en este turno
  m_t -> self.memoria (todo lo acumulado en turnos anteriores de la sesion)
  g   -> self.objetivo (ver arriba)
  a_t -> la accion que regresa actuar() (responder, pedir_confirmacion o
         escalar_seguridad)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from intenciones import (
    FALLBACK, MENSAJE_ALERTA, RUTINAS, PRECIOS, INFO_INGREDIENTES,
)
from chatbot_v2 import detectar_alerta, detectar_intencion_ml, extraer_entidades
import inferencia_imagen

UMBRAL_CONFIANZA_INTENCION = 0.30  # mismo umbral que ya usaba el Avance 2


class AgenteSeoulGlow:
    """Agente hibrido (reactivo + deliberativo con objetivos y memoria)
    para el asistente de skincare de Seoul Glow. Una instancia = una
    conversacion con una clienta; self.memoria es la memoria de ESA sesion
    (no se comparte entre clientas, igual que el historial de chatbot_v1/v2)."""

    # Las 8 caracteristicas de agente inteligente de Tema 11 y como las
    # cubre esta clase, documentado aqui para el reporte tecnico y para
    # quien lea el codigo:
    #   Autonomia       -> actuar() decide sin pedir aprobacion paso a paso
    #   Percepcion       -> percibir() interpreta texto y, si hay, imagen
    #   Razonamiento     -> _decidir() combina intencion + entidades + confianza
    #   Planeacion       -> _decidir() elige entre responder/confirmar/escalar
    #   Memoria          -> self.memoria + _tipo_piel_recordado()
    #   Uso de herramientas -> llama a los clasificadores entrenados (SVM, ResNet50)
    #   Adaptabilidad    -> usa modelos entrenados, no solo reglas fijas (salvo seguridad)
    #   Sociabilidad     -> dialoga en lenguaje natural, explica sus decisiones

    def __init__(self, umbral_confianza_intencion: float = UMBRAL_CONFIANZA_INTENCION):
        self.umbral_confianza_intencion = umbral_confianza_intencion
        self.memoria = []  # m_t: lista de turnos {obs, accion, resultado}
        self.objetivo = (
            "Identificar el tipo de piel de la clienta y darle la rutina "
            "correcta, sin actuar nunca sobre una prediccion (de texto o de "
            "foto) en la que el modelo no confia; en ese caso, preguntar en "
            "vez de adivinar. La seguridad de la piel de la clienta siempre "
            "tiene prioridad sobre dar una respuesta rapida."
        )

    # ----------------------------------------------------------------- #
    # PERCIBIR: o_t
    # ----------------------------------------------------------------- #
    def percibir(self, mensaje: str, ruta_imagen: str = None) -> dict:
        obs = {
            "mensaje": mensaje,
            "ruta_imagen": ruta_imagen,
            "alerta": detectar_alerta(mensaje),
        }
        if obs["alerta"]:
            return obs  # la capa reactiva no necesita nada mas

        intencion, confianza = detectar_intencion_ml(mensaje, self.umbral_confianza_intencion)
        obs["intencion"] = intencion
        obs["confianza_intencion"] = confianza
        obs["entidades"] = extraer_entidades(mensaje)

        if ruta_imagen:
            if inferencia_imagen.modelo_disponible():
                obs["imagen"] = inferencia_imagen.predecir_tipo_piel(ruta_imagen)
            else:
                obs["imagen"] = None
                obs["imagen_error"] = "modelo de imagen no disponible todavia"
        return obs

    # ----------------------------------------------------------------- #
    # CAPA REACTIVA: regla fija, sin cambios respecto al Avance 1/2
    # ----------------------------------------------------------------- #
    def _capa_reactiva(self, obs: dict):
        if obs["alerta"]:
            return {
                "accion": "escalar_seguridad",
                "respuesta": MENSAJE_ALERTA,
                "razon": "Se detecto una palabra de alerta (posible reaccion en la piel). "
                         "Regla fija, revisada antes que cualquier modelo; nunca se decide "
                         "esto con un clasificador estadistico.",
            }
        return None

    # ----------------------------------------------------------------- #
    # MEMORIA: igual idea que AgenteConMemoria, adaptada al dominio
    # ----------------------------------------------------------------- #
    def _tipo_piel_recordado(self):
        """Si en un turno anterior de esta sesion ya se establecio (con
        confianza suficiente, por texto o por foto confirmada) el tipo de
        piel de la clienta, se reutiliza en vez de volver a preguntar.
        Se recorre la memoria del mas reciente al mas viejo porque un dato
        mas nuevo pesa mas que uno viejo (p. ej. corrige uno anterior)."""
        for turno in reversed(self.memoria):
            tipo = turno.get("resultado", {}).get("tipo_piel_confirmado")
            if tipo:
                return tipo
        return None

    # ----------------------------------------------------------------- #
    # CAPA DELIBERATIVA: decide y PLANEA la accion usando o_t, m_t y g
    # ----------------------------------------------------------------- #
    def _decidir(self, obs: dict) -> dict:
        intencion = obs["intencion"]
        entidades = obs["entidades"]
        tipo_piel_memoria = self._tipo_piel_recordado()

        # Una foto sin una intencion clara de todos modos esta preguntando
        # implicitamente "que rutina me conviene": planeacion simple, no
        # una regla reactiva, porque depende de obs (hay imagen) y de que
        # la intencion de texto no haya ganado ya con mas certeza.
        if obs.get("imagen") and intencion in ("fallback", "saludo"):
            intencion = "consultar_rutina"

        resultado = {"intencion": intencion, "tipo_piel_confirmado": None}

        if intencion == "consultar_rutina":
            return self._decidir_rutina(obs, entidades, tipo_piel_memoria, resultado)

        if intencion == "consultar_ingredientes":
            ingr = entidades.get("ingrediente")
            resultado["respuesta"] = INFO_INGREDIENTES.get(ingr) or (
                "Sobre que ingrediente quieres saber? Por ejemplo niacinamida, "
                "acido hialuronico, centella asiatica, mucina de caracol, "
                "retinol o vitamina C."
            )
            resultado["razon"] = f"Intencion '{intencion}' con confianza {obs['confianza_intencion']:.0%}; ingrediente detectado: {ingr or 'ninguno'}."
            return resultado

        if intencion == "consultar_precio":
            prod = entidades.get("producto")
            if prod in PRECIOS:
                resultado["respuesta"] = f"El {prod.replace('_', ' ')} cuesta ${PRECIOS[prod]} MXN."
            else:
                resultado["respuesta"] = (
                    "De que producto quieres el precio? limpiador, tonico, serum, "
                    "mascarilla, protector solar o crema."
                )
            resultado["razon"] = f"Intencion '{intencion}' con confianza {obs['confianza_intencion']:.0%}; producto detectado: {prod or 'ninguno'}."
            return resultado

        if intencion == "consultar_envio":
            resultado["respuesta"] = (
                "Hacemos envios a todo Mexico: llegan en 3 a 5 dias habiles con guia "
                "rastreable. El envio cuesta $99 MXN y es gratis en compras mayores a $800 MXN."
            )
            resultado["razon"] = f"Intencion '{intencion}' con confianza {obs['confianza_intencion']:.0%}."
            return resultado

        if intencion == "soporte_posventa":
            pedido = entidades.get("numero_pedido")
            if pedido:
                resultado["respuesta"] = (
                    f"Ya tengo tu pedido {pedido}. Cuentame que paso (producto "
                    "incompleto, cambio o devolucion) y te doy los siguientes pasos; "
                    "tienes 5 dias desde que lo recibiste para cambios o devoluciones."
                )
            else:
                resultado["respuesta"] = (
                    "Para ayudarte con tu cambio, devolucion o pedido, pasame tu "
                    "numero de pedido (6 digitos)."
                )
            resultado["razon"] = f"Intencion '{intencion}' con confianza {obs['confianza_intencion']:.0%}; numero de pedido: {pedido or 'ninguno'}."
            return resultado

        if intencion == "saludo":
            resultado["respuesta"] = (
                "Hola, soy el asistente virtual de Seoul Glow. Puedo ayudarte con "
                "rutinas, ingredientes, precios, envios y cambios. En que te ayudo?"
            )
            resultado["razon"] = "Saludo detectado."
            return resultado

        if intencion == "despedida":
            resultado["respuesta"] = "Gracias por escribir a Seoul Glow. Que tengas un dia con mucho glow."
            resultado["razon"] = "Despedida detectada."
            return resultado

        resultado["respuesta"] = FALLBACK
        resultado["razon"] = (
            f"Ninguna intencion supero el umbral de confianza "
            f"({obs['confianza_intencion']:.0%} < {self.umbral_confianza_intencion:.0%})."
        )
        return resultado

    def _decidir_rutina(self, obs, entidades, tipo_piel_memoria, resultado):
        """Aqui vive el objetivo del agente en accion: decide entre
        responder, pedir confirmacion o usar la memoria, nunca actuando
        sobre una prediccion de imagen de baja confianza."""
        imagen = obs.get("imagen")
        tipo_texto = entidades.get("tipo_piel")

        # Caso 1: hay foto y el modelo SI confia (>= umbral). La foto es
        # evidencia mas directa que una autodescripcion, igual criterio que
        # en chatbot_v2 (la foto manda sobre el texto), pero ahora con el
        # umbral de confianza de por medio.
        if imagen and imagen["confiable"]:
            tipo = imagen["tipo_piel"]
            resultado["tipo_piel_confirmado"] = tipo
            resultado["respuesta"] = (
                f"Por tu foto, tu piel es tipo {tipo} (confianza {imagen['confianza']:.0%}). "
                f"{RUTINAS[tipo]}"
            )
            resultado["razon"] = (
                f"Prediccion de imagen '{tipo}' con confianza {imagen['confianza']:.0%}, "
                f">= umbral ({inferencia_imagen.UMBRAL_CONFIANZA_IMAGEN:.0%}); se actua sobre ella."
            )
            return resultado

        # Caso 2: hay foto pero el modelo NO confia (< umbral). Este es
        # exactamente el comportamiento que pidio el profesor: pedir
        # confirmacion en vez de adivinar. Si el texto de este MISMO
        # mensaje ya trae un tipo de piel, se usa ese en vez de preguntar
        # de nuevo (planeacion: no repetir una pregunta cuya respuesta ya
        # esta disponible).
        if imagen and not imagen["confiable"]:
            if tipo_texto:
                resultado["tipo_piel_confirmado"] = tipo_texto
                resultado["respuesta"] = (
                    f"Tu foto no fue del todo concluyente (confianza "
                    f"{imagen['confianza']:.0%}), pero con lo que me cuentas tu piel "
                    f"es tipo {tipo_texto}. {RUTINAS[tipo_texto]}"
                )
                resultado["razon"] = (
                    f"Imagen por debajo del umbral ({imagen['confianza']:.0%} < "
                    f"{inferencia_imagen.UMBRAL_CONFIANZA_IMAGEN:.0%}); se uso el tipo_piel "
                    f"del texto del mismo mensaje en su lugar."
                )
                return resultado
            resultado["respuesta"] = (
                f"Tu foto no fue del todo clara para mi (confianza "
                f"{imagen['confianza']:.0%}, mas probable: {imagen['tipo_piel']}). "
                "Para no darte una rutina equivocada, prefiero confirmar contigo: "
                "dirias que tu piel es grasa, seca, mixta, sensible, normal o con "
                "tendencia a acne?"
            )
            resultado["razon"] = (
                f"Imagen por debajo del umbral de confianza "
                f"({imagen['confianza']:.0%} < {inferencia_imagen.UMBRAL_CONFIANZA_IMAGEN:.0%}); "
                "se pide confirmacion en vez de actuar sobre una prediccion poco confiable "
                "(objetivo del agente: nunca adivinar el tipo de piel)."
            )
            resultado["accion"] = "pedir_confirmacion"
            return resultado

        # Caso 3: no hay foto en este turno. Se usa el texto de este
        # mensaje; si no trae tipo de piel, se recurre a la MEMORIA de la
        # sesion antes de preguntar desde cero.
        tipo = tipo_texto or tipo_piel_memoria
        if tipo in RUTINAS:
            resultado["tipo_piel_confirmado"] = tipo
            if tipo_texto:
                resultado["respuesta"] = f"Para piel {tipo.replace('_', ' ')}: {RUTINAS[tipo]}"
                resultado["razon"] = "Tipo de piel detectado en el texto de este mensaje."
            else:
                resultado["respuesta"] = (
                    f"Como ya me habias dicho que tu piel es {tipo.replace('_', ' ')}: "
                    f"{RUTINAS[tipo]}"
                )
                resultado["razon"] = "Tipo de piel reutilizado de la memoria de esta sesion (no se volvio a preguntar)."
            return resultado

        resultado["respuesta"] = (
            "Cuentame, tu piel es grasa, seca, mixta, sensible, normal o con "
            "tendencia a acne? Tambien puedes mandarme una foto y te digo que "
            "rutina te conviene."
        )
        resultado["razon"] = "No hay tipo de piel ni en el texto, ni en la foto, ni en la memoria de la sesion."
        return resultado

    # ----------------------------------------------------------------- #
    # ACTUAR + RETROALIMENTAR: a_t = pi(o_t, m_t, g); guarda el turno en m_t
    # ----------------------------------------------------------------- #
    def actuar(self, mensaje: str, ruta_imagen: str = None) -> dict:
        obs = self.percibir(mensaje, ruta_imagen)

        accion_reactiva = self._capa_reactiva(obs)
        if accion_reactiva is not None:
            resultado = accion_reactiva
            capa = "reactiva"
        else:
            resultado = self._decidir(obs)
            resultado.setdefault("accion", "pedir_confirmacion" if "accion" in resultado else "responder")
            capa = "deliberativa"

        turno = {"obs": obs, "resultado": resultado, "capa": capa}
        self.memoria.append(turno)  # retroalimentar: este turno pasa a formar parte de m_{t+1}
        return {
            "respuesta": resultado["respuesta"],
            "capa_usada": capa,
            "accion": resultado.get("accion", "responder"),
            "razon": resultado.get("razon", ""),
            "detalle": obs,
        }

    # ----------------------------------------------------------------- #
    # EXPLICAR: transparencia del razonamiento, igual proposito que
    # AgenteConObjetivos.explicar() en el notebook del profesor
    # ----------------------------------------------------------------- #
    def explicar(self, n_turno: int = -1) -> str:
        if not self.memoria:
            return "Todavia no hay ninguna interaccion que explicar."
        turno = self.memoria[n_turno]
        return (
            f"Capa usada: {turno['capa']}. Accion: {turno['resultado'].get('accion', 'responder')}. "
            f"Razon: {turno['resultado'].get('razon', 'sin razon registrada')}"
        )

    def reiniciar_memoria(self):
        self.memoria = []


def crear_agente() -> AgenteSeoulGlow:
    return AgenteSeoulGlow()


if __name__ == "__main__":
    agente = crear_agente()

    print("=== Prueba 1: saludo ===")
    r = agente.actuar("Hola buenas tardes")
    print(r["respuesta"], "\n[", agente.explicar(), "]\n")

    print("=== Prueba 2: rutina por texto, tipo de piel claro ===")
    r = agente.actuar("Tengo la piel grasa, que rutina me recomiendan?")
    print(r["respuesta"], "\n[", agente.explicar(), "]\n")

    print("=== Prueba 3: memoria (misma sesion, ya no deberia preguntar) ===")
    r = agente.actuar("Y que ingrediente ayuda con las manchas?")
    print(r["respuesta"], "\n[", agente.explicar(), "]\n")

    print("=== Prueba 4: capa reactiva (alerta de seguridad) ===")
    r = agente.actuar("Se me irrito mucho la piel con el tonico, me arde")
    print(r["respuesta"], "\n[", agente.explicar(), "]\n")

    print("=== Prueba 5: segunda clienta, sesion nueva, sin memoria previa ===")
    agente2 = crear_agente()
    r = agente2.actuar("Que rutina es buena para mi piel?")
    print(r["respuesta"], "\n[", agente2.explicar(), "]\n")
