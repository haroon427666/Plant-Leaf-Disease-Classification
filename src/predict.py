"""Inference helpers shared by the Streamlit app and sanity checks."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

from src.config import CLASS_NAMES, IMG_SIZE


def preprocess_pil(image: Image.Image, img_size: tuple[int, int] = IMG_SIZE) -> np.ndarray:
    """Convert a PIL image to a ``(1, H, W, 3)`` float32 array in [0, 255].

    The model contains its own Rescaling(1/255) layer, so the same raw-pixel
    representation is used here as in the ``tf.data`` training pipeline.
    """
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize(img_size, Image.Resampling.LANCZOS)
    arr = np.asarray(image, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def predict_probabilities(model, image: Image.Image, img_size: tuple[int, int] = IMG_SIZE) -> np.ndarray:
    """Run one forward pass and return the 38-class probability vector."""
    arr = preprocess_pil(image, img_size=img_size)
    # The input layer is named ``leaf_image``; passing a dict avoids Keras 3
    # structure warnings when the functional model is called directly.
    probs = model({"leaf_image": arr}, training=False).numpy()[0]
    return probs.astype(np.float64)


def top_k_predictions(probs: np.ndarray, k: int = 3, class_names: list[str] | None = None) -> list[dict]:
    """Return ``k`` predictions sorted by confidence, with readable labels."""
    from src.config import CLASS_NAMES as DEFAULT_CLASSES, condition_name, crop_name, is_healthy, pretty_class_name

    names = class_names or DEFAULT_CLASSES
    order = np.argsort(probs)[::-1][:k]
    results = []
    for idx in order:
        cls = names[int(idx)]
        results.append(
            {
                "index": int(idx),
                "class_name": cls,
                "crop": crop_name(cls),
                "condition": condition_name(cls),
                "pretty_name": pretty_class_name(cls),
                "healthy": is_healthy(cls),
                "confidence": float(probs[int(idx)]),
            }
        )
    return results
