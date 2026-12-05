"""
grad_cam.py

Explicabilidad para el clasificador de imagen (Tema 10.4: Grad-CAM). Para
unas pocas imagenes de ejemplo, muestra en que region de la foto se fijo
el modelo para decidir su prediccion, superpuesta como mapa de calor.

Limitacion que se declara a proposito (mismo espiritu que el notebook del
curso): como las imagenes de entrada son de 96x96 para controlar el costo
de computo (solo CPU), el mapa de activaciones de la ultima convolucion de
ResNet50 es de apenas 3x3. Es una explicacion real, pero de resolucion muy
baja: sirve para ver a qué CUADRANTE de la cara se le presto mas atencion,
no un contorno fino.
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

MODEL_PATH = "/home/claude/final_proyecto/repo/modelos/clasificador_imagen_resnet50_v2.keras"
GRAF_DIR = Path("/home/claude/final_proyecto/repo/graficas")
CLASSES = ["dry", "normal", "oily"]
IMG_SIZE = 96
ULTIMA_CONV = "conv5_block3_out"


def cargar_modelo():
    return tf.keras.models.load_model(MODEL_PATH, custom_objects={"preprocess_input": preprocess_input})


def grad_cam(modelo, x):
    """x: array (1, IMG_SIZE, IMG_SIZE, 3) SIN preprocesar (0-255), igual
    que recibe el modelo completo (el preprocess_input ya esta adentro,
    como una capa Lambda).

    En vez de reconstruir un tf.keras.Model que reconecte una capa de
    adentro del submodelo "resnet50" (Keras 3 no deja hacer eso con un
    modelo Funcional anidado: "Output ... is not connected to inputs"),
    se reproduce el forward pass llamando cada capa a mano, DENTRO de la
    GradientTape, y se observa (`tape.watch`) el tensor de salida de
    resnet50 (que para un ResNet50 con include_top=False YA ES el mapa de
    la ultima convolucion, no hace falta buscar una capa interna mas)."""
    aug = modelo.get_layer("aumento_datos")
    lam = modelo.get_layer("lambda")
    base = modelo.get_layer("resnet50")
    gap = modelo.get_layer("global_average_pooling2d")
    drop = modelo.get_layer("dropout")
    dense = modelo.get_layer("dense")

    x_t = tf.convert_to_tensor(x)
    with tf.GradientTape() as tape:
        x_a = aug(x_t, training=False)
        x_p = lam(x_a)
        conv_out = base(x_p, training=False)
        tape.watch(conv_out)
        pooled = gap(conv_out)
        pooled = drop(pooled, training=False)
        preds = dense(pooled)
        clase_pred = tf.argmax(preds[0])
        score = preds[:, clase_pred]
    grads = tape.gradient(score, conv_out)
    pesos = tf.reduce_mean(grads, axis=(0, 1, 2))
    mapa = tf.reduce_sum(tf.multiply(pesos, conv_out[0]), axis=-1)
    mapa = tf.nn.relu(mapa)
    mapa = mapa / (tf.reduce_max(mapa) + 1e-8)
    return mapa.numpy(), int(clase_pred), float(preds[0, clase_pred])


def guardar_superposicion(ruta_imagen, mapa, clase, confianza, out_path):
    from PIL import Image

    img = Image.open(ruta_imagen).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    mapa_img = Image.fromarray(np.uint8(255 * mapa)).resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)

    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    axes[0].imshow(img)
    axes[0].set_title("Foto original")
    axes[0].axis("off")
    axes[1].imshow(img)
    axes[1].imshow(mapa_img, cmap="jet", alpha=0.5)
    axes[1].set_title(f"Grad-CAM: {CLASSES[clase]} ({confianza:.0%})")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    modelo = cargar_modelo()
    DATA_DIR = Path("/home/claude/final_proyecto/dataset_raw/Oily-Dry-Skin-Types/test")

    ejemplos = []
    for c in CLASSES:
        archivos = sorted((DATA_DIR / c).glob("*.jpg"))
        if archivos:
            ejemplos.append((archivos[0], c))

    for ruta, clase_real in ejemplos:
        img = tf.keras.utils.load_img(ruta, target_size=(IMG_SIZE, IMG_SIZE))
        x = np.expand_dims(np.array(img).astype("float32"), axis=0)
        mapa, clase_pred, confianza = grad_cam(modelo, x)
        out_path = GRAF_DIR / f"grad_cam_{clase_real}.png"
        guardar_superposicion(ruta, mapa, clase_pred, confianza, out_path)
        print(f"real={clase_real} prediccion={CLASSES[clase_pred]} confianza={confianza:.3f} -> {out_path}")


if __name__ == "__main__":
    main()
