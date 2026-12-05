"""
pruebas_multimodal.py

Evidencia de ejecucion del chatbot extendido (Avance 2): conversaciones
reales, algunas solo de texto (para mostrar que el reemplazo del detector
de intencion por el SVM no rompio nada del Avance 1) y otras con una foto
real del conjunto de prueba del dataset de imagenes (nunca vista durante
el entrenamiento), para mostrar la integracion multimodal funcionando de
principio a fin.
"""
import glob
import json

from chatbot_v2 import responder_multimodal

DATA_DIR = "/home/claude/proyecto2/imagenes_raw/Oily-Dry-Skin-Types/test"

casos = [
    ("Hola buenas tardes", None),
    ("Cuanto cuesta el serum de niacinamida", None),
    ("Que hace la mucina de caracol", None),
    ("Mi pedido 482913 llego incompleto", None),
    ("Se me irrito la piel con el tonico que compre", None),
    ("Cual es la capital de Francia", None),
    ("Que rutina me recomiendan?", sorted(glob.glob(f"{DATA_DIR}/dry/*.jpg"))[0]),
    ("Que rutina me recomiendan?", sorted(glob.glob(f"{DATA_DIR}/oily/*.jpg"))[0]),
    ("Que rutina me recomiendan?", sorted(glob.glob(f"{DATA_DIR}/normal/*.jpg"))[0]),
    ("Gracias, hasta luego", None),
]

if __name__ == "__main__":
    resultados = []
    for mensaje, imagen in casos:
        t = responder_multimodal(mensaje, imagen)
        etiqueta_img = f" [+ foto de prueba: {imagen.split('/')[-2]}]" if imagen else ""
        print(f"Tu: {mensaje}{etiqueta_img}")
        print(f"Bot ({t['intencion']}, confianza={t['confianza_intencion']:.2f}): {t['bot']}")
        if t["info_imagen"]:
            print(f"    [clasificador de imagen predijo: {t['info_imagen']}]")
        print()
        resultados.append(t)

    with open("datos/evidencia_multimodal.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)
    print(f"{len(resultados)} conversaciones guardadas en datos/evidencia_multimodal.json")
