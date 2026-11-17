"""
dataset_intenciones.py

Conjunto de datos de entrenamiento para el clasificador de intenciones
conversacionales de Seoul Glow (Avance de proyecto 2).

Son mensajes escritos a mano simulando cómo clientas reales escriben por
WhatsApp/Instagram: con variación de formalidad, sinónimos, errores típicos
de escritura rápida y sin acentos en algunos casos. Las 7 intenciones son
las mismas definidas en el Avance de proyecto 1; se agrega aquí la clase
"fallback" con mensajes fuera de alcance para que el clasificador también
aprenda a reconocer lo que NO le corresponde responder.

La alerta de seguridad (posible reacción en la piel) NO se incluye como
clase de este clasificador: se mantiene, igual que en el Avance 1, como una
regla dura que se revisa ANTES de cualquier clasificación probabilística.
Un clasificador estadístico puede equivocarse; decidir si se canaliza a una
persona ante una posible reacción en la piel no es una decisión que deba
depender de una probabilidad.
"""

import csv
import os

DATASET = []


def agregar(intencion, mensajes):
    for m in mensajes:
        DATASET.append((m, intencion))


agregar("saludo", [
    "Hola",
    "Buenas tardes",
    "Buenos dias",
    "Hola buenas",
    "Que tal",
    "Hola! necesito ayuda",
    "Buenas noches",
    "Hola, alguien me puede ayudar?",
    "Hola, quisiera preguntar algo",
    "Hey, hola",
    "Buen dia",
    "Hola, esta alguien ahi?",
    "Hola, soy nueva por aqui",
    "Que onda",
    "Hola buenas tardes como estan",
    "Hola disculpen la hora",
    "Hola! primera vez que les escribo",
    "Buenas, tengo unas dudas",
    "Hola equipo de Seoul Glow",
    "Hola, me pueden atender?",
    "Hola, una pregunta rapida",
    "Hola, como estan?",
    "Buenas tardes, tengo una consulta",
    "Hola, espero esten bien",
    "Hola a todos",
])

agregar("consultar_rutina", [
    "Que rutina me recomiendan para piel grasa?",
    "Cual seria una buena rutina para piel seca?",
    "Tengo piel mixta, que rutina me sugieren?",
    "Que pasos debo seguir en mi rutina de skincare?",
    "Mi piel es sensible, que rutina me recomiendan?",
    "Necesito una rutina coreana basica",
    "Como armo una rutina de 5 pasos?",
    "Que rutina es buena para piel con acne?",
    "Recomiendenme una rutina para piel normal",
    "Que orden debo seguir para aplicar mis productos?",
    "Tengo piel grasa y con poros abiertos, que rutina me sirve?",
    "Cual es la rutina de dia y cual la de noche?",
    "Que productos necesito para empezar una rutina coreana?",
    "Mi piel es mixta con zona T grasosa, que rutina me conviene?",
    "Necesito una rutina simple, no tengo mucho tiempo",
    "Que rutina recomiendan para piel seca y sensible?",
    "Como debo cuidar mi piel en las mananas?",
    "Que pasos lleva el skincare coreano?",
    "Tengo piel madura, que rutina me sugieren?",
    "Cual es el orden correcto, tonico o serum primero?",
    "Que rutina nocturna me recomiendan?",
    "Necesito ayuda armando mi rutina desde cero",
    "Mi piel es grasa pero se reseca en invierno, que hago?",
    "Que rutina minimalista me recomiendan?",
    "Cuantos pasos deberia tener mi rutina diaria?",
    "Que rutina va bien con piel propensa a brotes?",
    "Recomiendenme pasos para piel deshidratada",
    "Como organizo mi rutina de skincare coreano?",
    "Que rutina es ideal si tengo piel mixta a grasa?",
    "Necesito una rutina para piel sensible y con rojez",
])

agregar("consultar_ingredientes", [
    "Para que sirve la niacinamida?",
    "El retinol se puede usar de dia?",
    "Que hace el acido hialuronico?",
    "Es seguro usar vitamina C con niacinamida?",
    "Que beneficios tiene el centella asiatica?",
    "El acido salicilico sirve para el acne?",
    "Que es el snail mucin y para que sirve?",
    "Puedo mezclar retinol con acido glicolico?",
    "Que hace el extracto de te verde en skincare?",
    "El colageno en crema realmente funciona?",
    "Que ingredientes debo evitar si tengo piel sensible?",
    "Para que sirve el acido azelaico?",
    "El peptide complex que beneficios da?",
    "Que hace la ceramida en los hidratantes?",
    "Es bueno el AHA para piel seca?",
    "Que diferencia hay entre BHA y AHA?",
    "El aceite de rosa mosqueta sirve para cicatrices?",
    "Para que sirve el extracto de manzanilla?",
    "El acido kojico aclara manchas?",
    "Que hace el panthenol en los productos?",
    "Es seguro usar retinol si estoy embarazada?",
    "Que ingredientes ayudan con el enrojecimiento?",
    "El zinc PCA para que sirve?",
    "Que beneficios tiene el aceite de semilla de uva?",
    "El bakuchiol es un sustituto real del retinol?",
    "Para que sirve el acido lactico?",
    "Que hace la manteca de karite en los labiales?",
    "El extracto de regaliz aclara la piel?",
    "Que ingredientes son buenos para poros dilatados?",
    "Es bueno combinar vitamina C con protector solar?",
])

agregar("consultar_precio", [
    "Cuanto cuesta el serum de niacinamida?",
    "Cual es el precio del protector solar?",
    "Cuanto sale la mascarilla de arcilla?",
    "Que precio tiene el tonico de centella?",
    "Cuanto cuesta el kit de rutina completa?",
    "Hay descuento en el limpiador de arroz?",
    "Cuanto cuesta el hidratante de acido hialuronico?",
    "Que precio manejan en el serum de vitamina C?",
    "Cuanto sale el paquete de mascarillas?",
    "Tienen promocion en el combo de limpieza?",
    "Cual es el precio del contorno de ojos?",
    "Cuanto cuesta el exfoliante de acido salicilico?",
    "Hay descuento si compro varios productos?",
    "Que precio tiene el protector solar en gel?",
    "Cuanto sale el set de iniciacion coreana?",
    "Me pueden decir el precio del serum de retinol?",
    "Cuanto cuesta el balsamo limpiador?",
    "Tienen oferta en la crema de noche?",
    "Que precio tiene el tonico exfoliante?",
    "Cuanto sale el paquete de 3 mascarillas?",
    "Hay algun codigo de descuento disponible?",
    "Que precio tiene el kit para piel grasa?",
    "Cuanto cuesta el serum de centella asiatica?",
    "Tienen precio especial para clientas frecuentes?",
    "Cuanto cuesta el protector solar en spray?",
])

agregar("consultar_envio", [
    "Cuanto tarda el envio a Monterrey?",
    "Hacen envios a todo Mexico?",
    "Cuanto cuesta el envio?",
    "Cuanto tiempo tarda en llegar mi pedido?",
    "Hacen envio internacional?",
    "Puedo rastrear mi pedido?",
    "Cuanto tarda el envio a CDMX?",
    "Tienen envio gratis desde cierto monto?",
    "Que paqueteria usan para enviar?",
    "Cuanto tarda en llegar a Guadalajara?",
    "Hacen entregas el fin de semana?",
    "Cual es el tiempo estimado de entrega?",
    "Puedo recoger mi pedido en tienda?",
    "Hacen envios a Estados Unidos?",
    "Cuanto cuesta el envio express?",
    "Mi pedido ya salio de bodega?",
    "Cuanto tiempo tarda en llegar a provincia?",
    "Tienen numero de guia para rastrear?",
    "Hacen envios los domingos?",
    "Cuanto tarda en procesarse mi pedido antes de enviarse?",
    "Puedo cambiar la direccion de envio?",
    "Que pasa si no estoy cuando llega el paquete?",
    "Tienen envio el mismo dia?",
    "Cuanto cuesta enviar a Cancun?",
    "Hacen envios a zonas rurales?",
])

agregar("soporte_posventa", [
    "Quiero hacer un cambio de mi pedido 482913",
    "Mi pedido llego danado, que hago?",
    "Quiero devolver un producto que no me gusto",
    "Puedo cambiar un producto por otro?",
    "Mi pedido 391028 no ha llegado",
    "Recibi el producto equivocado",
    "Como solicito un reembolso?",
    "Mi pedido llego incompleto",
    "Quiero cancelar mi pedido 220456",
    "Compre el producto equivocado, puedo cambiarlo?",
    "El empaque llego roto",
    "Quiero reportar un problema con mi orden",
    "Mi pedido 558102 sigue sin salir de bodega",
    "Puedo cambiar el serum que compre por el de otro tipo de piel?",
    "No recibi factura de mi compra",
    "Mi pedido se cancelo solo, que paso?",
    "Quiero una nota de credito en vez de reembolso",
    "El producto que recibi esta vencido",
    "Puedo regresar un producto abierto?",
    "Mi numero de pedido es 674521 y no llega",
    "Quiero reportar que el producto vino sin sello de seguridad",
    "Necesito ayuda con mi pedido 103847",
    "Compre dos del mismo producto por error",
    "Como hago una devolucion?",
    "Mi pedido 902331 tiene un producto faltante",
])

agregar("despedida", [
    "Gracias, hasta luego",
    "Muchas gracias por la ayuda",
    "Perfecto, gracias",
    "Ya quedo, muchas gracias",
    "Gracias, eso era todo",
    "Nos vemos, gracias",
    "Listo, gracias por todo",
    "Muy amables, hasta pronto",
    "Gracias, que tengan buen dia",
    "Perfecto, era todo lo que necesitaba",
    "Gracias por la informacion",
    "Ok gracias, adios",
    "Gracias, bye",
    "Muchisimas gracias, hasta luego",
    "Todo claro, gracias",
    "Gracias, nos vemos luego",
    "Eso es todo, gracias",
    "Gracias por su tiempo",
    "Vale, gracias por todo",
    "Ya con esto me quedo claro, gracias",
])

agregar("fallback", [
    "Cual es la capital de Francia?",
    "Quiero cancelar mi contrato de telefonia",
    "Me puedes ayudar con mi tarea de matematicas?",
    "Que clima hace hoy?",
    "Cuanto es 25 por 4?",
    "Recomiendame una pelicula",
    "Sabes cocinar pasta?",
    "Quien gano el mundial pasado?",
    "Me ayudas a escribir un correo para mi jefe?",
    "Cual es la mejor laptop para programar?",
    "Que hora es en Tokio?",
    "Puedes ayudarme con mi curriculum?",
    "Cual es el significado de la vida?",
    "Que opinas de la bolsa de valores?",
    "Me recomiendas un libro?",
    "Como se dice gracias en japones?",
    "Puedes resolver esta ecuacion?",
    "Que partido politico es mejor?",
    "Sabes de mecanica automotriz?",
    "Me ayudas con mi presupuesto mensual?",
    "Cual es la capital de Peru?",
    "Puedes traducir esto al ingles?",
    "Que opinas del nuevo telefono que salio?",
    "Ayudame a planear un viaje a Europa",
    "Cual es tu serie favorita?",
])


def guardar_csv(ruta):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["texto", "intencion"])
        writer.writerows(DATASET)
    print(f"Guardados {len(DATASET)} ejemplos en {ruta}")

    from collections import Counter
    conteo = Counter(i for _, i in DATASET)
    print("\nEjemplos por intencion:")
    for intencion, n in sorted(conteo.items(), key=lambda x: -x[1]):
        print(f"  {intencion:25s} {n}")


if __name__ == "__main__":
    guardar_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "datos", "dataset_intenciones.csv"))
