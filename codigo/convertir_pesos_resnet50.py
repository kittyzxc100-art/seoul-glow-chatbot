"""
Conversion de los pesos ImageNet originales de ResNet50 (formato Keras clasico
de 2017, nombres tipo 'res2a_branch2a') al formato moderno de
tf.keras.applications.ResNet50 (nombres tipo 'conv2_block1_1_conv').

Motivo: en este entorno, storage.googleapis.com (host oficial de Keras para
pesos preentrenados) esta bloqueado por la politica de red del sandbox. La
unica fuente real de los pesos de ImageNet alcanzable es el release original
en GitHub (github.com/fchollet/deep-learning-models), pero ese archivo usa
la convencion de nombres antigua de Keras 1.x, incompatible por nombre y por
orden interno con la arquitectura moderna. Este script hace el mapeo
explicito capa por capa (arquitectura identica, solo cambian nombres/orden)
y valida el resultado con una prediccion real antes de usarlo.
"""
import re

import h5py
import numpy as np
import tensorflow as tf

OLD_NOTOP = "/home/claude/proyecto2/pretrained/resnet50_notop.h5"
OLD_TOP = "/home/claude/proyecto2/pretrained/resnet50_top.h5"
OUT_CLEAN = "/home/claude/proyecto2/pretrained/resnet50_imagenet_notop_clean.weights.h5"

STAGE_BLOCKS = {2: 3, 3: 4, 4: 6, 5: 3}
LETTERS = "abcdefgh"


def build_mapping():
    mapping = [("conv1", "conv1_conv", "conv"), ("bn_conv1", "conv1_bn", "bn")]
    for stage in (2, 3, 4, 5):
        for i in range(STAGE_BLOCKS[stage]):
            letter = LETTERS[i]
            b = i + 1
            mapping += [
                (f"res{stage}{letter}_branch2a", f"conv{stage}_block{b}_1_conv", "conv"),
                (f"bn{stage}{letter}_branch2a", f"conv{stage}_block{b}_1_bn", "bn"),
                (f"res{stage}{letter}_branch2b", f"conv{stage}_block{b}_2_conv", "conv"),
                (f"bn{stage}{letter}_branch2b", f"conv{stage}_block{b}_2_bn", "bn"),
                (f"res{stage}{letter}_branch2c", f"conv{stage}_block{b}_3_conv", "conv"),
                (f"bn{stage}{letter}_branch2c", f"conv{stage}_block{b}_3_bn", "bn"),
            ]
            if i == 0:
                mapping += [
                    (f"res{stage}{letter}_branch1", f"conv{stage}_block{b}_0_conv", "conv"),
                    (f"bn{stage}{letter}_branch1", f"conv{stage}_block{b}_0_bn", "bn"),
                ]
    return mapping


def get_by_substr(group, substr):
    matches = [k for k in group.keys() if substr in k]
    assert len(matches) == 1, f"esperaba 1 match para '{substr}' en {list(group.keys())}, hallados {matches}"
    return group[matches[0]][:]


def get_by_suffix(group, pattern):
    """Empareja por el FINAL exacto de la clave (evita falsos positivos como
    '_branch2a' conteniendo '_b')."""
    matches = [k for k in group.keys() if re.search(pattern, k)]
    assert len(matches) == 1, f"esperaba 1 match para '{pattern}' en {list(group.keys())}, hallados {matches}"
    return group[matches[0]][:]


def transplant(model, h5file, mapping, var_mode):
    """var_mode: 'as_variance' trata running_std como varianza directamente;
    'square' lo eleva al cuadrado antes de usarlo como varianza."""
    for old_name, new_name, kind in mapping:
        group = h5file[old_name]
        layer = model.get_layer(new_name)
        if kind == "conv":
            kernel = get_by_suffix(group, r"_W(_\d+)?:0$")
            if len(layer.get_weights()) == 2:
                bias = get_by_suffix(group, r"_b(_\d+)?:0$")
                layer.set_weights([kernel, bias])
            else:
                layer.set_weights([kernel])
        else:
            gamma = get_by_substr(group, "gamma")
            beta = get_by_substr(group, "beta")
            mean = get_by_substr(group, "running_mean")
            std_or_var = get_by_substr(group, "running_std")
            var = std_or_var if var_mode == "as_variance" else std_or_var ** 2
            layer.set_weights([gamma, beta, mean, var])


def activation_report(base, x):
    feats = base.predict(x, verbose=0)
    return dict(
        shape=feats.shape,
        mean=float(np.mean(feats)),
        std=float(np.std(feats)),
        max_abs=float(np.max(np.abs(feats))),
        has_nan=bool(np.isnan(feats).any()),
    )


if __name__ == "__main__":
    import json

    mapping = build_mapping()
    print(len(mapping), "capas mapeadas (esperado 106)")

    # --- validacion end-to-end con el modelo completo (con top) ---
    f_top = h5py.File(OLD_TOP, "r")
    full = tf.keras.applications.ResNet50(weights=None, include_top=True, input_shape=(224, 224, 3))
    transplant(full, f_top, mapping, "as_variance")
    g = f_top["fc1000"]
    fc_w = get_by_suffix(g, r"_W(_\d+)?:0$")
    fc_b = get_by_suffix(g, r"_b(_\d+)?:0$")
    full.get_layer("predictions").set_weights([fc_w, fc_b])
    f_top.close()

    from tensorflow.keras.applications.resnet50 import preprocess_input
    from PIL import Image

    img = Image.open(
        "/home/claude/proyecto2/imagenes_raw/Oily-Dry-Skin-Types/train/oily/"
        "oily_3fe4adc9d6c9bcead953_jpg.rf.8abc15ab699864fe66a3425a69f21450.jpg"
    ).convert("RGB").resize((224, 224))
    x = preprocess_input(np.array(img)[None, ...].astype("float32"))
    preds = full.predict(x, verbose=0)[0]
    idx = json.load(open("/tmp/imagenet_class_index.json"))
    top5 = preds.argsort()[-5:][::-1]
    print("\nTop-5 predicciones ImageNet (mapeo validado, foto real de piel):")
    for i in top5:
        print(f"  {idx[str(i)][1]}: {preds[i]:.4f}")
    entropy = -np.sum(preds[preds > 1e-12] * np.log2(preds[preds > 1e-12]))
    print(f"entropia: {entropy:.3f} bits (aleatorio ~9.97, confiado <3)")

    # --- construir y guardar la base limpia (notop) para uso real en el proyecto ---
    f_notop = h5py.File(OLD_NOTOP, "r")
    base = tf.keras.applications.ResNet50(weights=None, include_top=False, input_shape=(224, 224, 3))
    transplant(base, f_notop, mapping, "as_variance")
    f_notop.close()
    base.save_weights(OUT_CLEAN)
    print(f"\nPesos limpios guardados en: {OUT_CLEAN}")
