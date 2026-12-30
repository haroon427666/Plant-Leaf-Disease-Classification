"""Grad-CAM visual explanations for the custom CNN (optional Streamlit feature)."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras

from src.config import IMG_SIZE
from src.models import get_last_conv_layer_name


def make_gradcam_heatmap(
    img_array: np.ndarray,
    model: keras.Model,
    last_conv_layer_name: str | None = None,
    pred_index: int | None = None,
) -> np.ndarray:
    """Return a [0, 1] Grad-CAM heatmap for the predicted (or chosen) class.

    The class score is taken from the **logits** (the output of the last Dense
    layer before softmax). With a saturated softmax (confidence near 100%) the
    softmax gradient can underflow to zero in float16/mixed precision and give
    an all-zero heatmap; logits keep the gradient well-conditioned. All heatmap
    arithmetic is done in float32 for the same reason.
    """
    if last_conv_layer_name is None:
        last_conv_layer_name = get_last_conv_layer_name(model)

    final_layer = model.layers[-1]
    use_logits = isinstance(final_layer, keras.layers.Dense) and len(final_layer.get_weights()) == 2

    # ``model.output`` is a list in some Keras 3 versions and a tensor in others;
    # ``model.outputs[0]`` is always the single output tensor for this model.
    if use_logits:
        # Penultimate layer output -> apply the final Dense kernel manually to
        # obtain pre-softmax scores (keeps the tape connected to the conv map).
        grad_model = keras.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv_layer_name).output, model.layers[-2].output],
        )
    else:
        grad_model = keras.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv_layer_name).output, model.outputs[0]],
        )

    image_tensor = tf.cast(img_array, tf.float32)
    with tf.GradientTape() as tape:
        # Feed a dict keyed by the input-layer name (works with Keras 3.6 and 3.15).
        conv_outputs, aux_output = grad_model({"leaf_image": image_tensor}, training=False)
        tape.watch(conv_outputs)
        if use_logits:
            kernel, bias = final_layer.get_weights()
            flat_features = tf.reshape(tf.cast(aux_output, tf.float32), (1, -1))
            scores = tf.matmul(flat_features, tf.cast(kernel, tf.float32)) + tf.cast(bias, tf.float32)
        else:
            scores = aux_output
        if pred_index is None:
            pred_index = int(np.argmax(scores[0].numpy()))
        class_channel = scores[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        raise RuntimeError("Grad-CAM gradients could not be computed for this model.")
    grads = tf.cast(grads, tf.float32)
    conv_maps = tf.cast(conv_outputs[0], tf.float32)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_maps * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    heatmap = heatmap / (max_val + 1e-8)
    return heatmap.numpy()


def overlay_gradcam(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.42,
    colormap: str = "jet",
) -> Image.Image:
    """Overlay a Grad-CAM heatmap on the RGB leaf image."""
    import matplotlib

    rgb = np.asarray(image.convert("RGB").resize(IMG_SIZE, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    heat = Image.fromarray(np.uint8(np.clip(heatmap, 0, 1) * 255)).resize(IMG_SIZE, Image.Resampling.BILINEAR)
    heat_arr = np.asarray(heat, dtype=np.float32) / 255.0
    jet = matplotlib.colormaps[colormap](heat_arr)[..., :3].astype(np.float32)
    overlay = np.clip((1.0 - alpha) * rgb + alpha * jet, 0.0, 1.0)
    return Image.fromarray(np.uint8(overlay * 255))
