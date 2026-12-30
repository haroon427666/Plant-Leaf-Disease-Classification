"""Custom CNN architectures for PlantVillage leaf disease classification.

Two configurations are defined so that their effect can be measured directly:

* Config A (``baseline``): a plain four-block Conv2D + MaxPooling CNN with a
  Flatten + Dense classifier. It has no augmentation, no Batch Normalization
  and no Dropout.
* Config B (``improved``): a deeper VGG-style CNN with two Conv-BN-ReLU layers
  per stage, on-the-fly data augmentation, Dropout, GlobalAveragePooling and a
  regularised Dense head. This is the model deployed in the Streamlit app.
"""

from __future__ import annotations

from tensorflow import keras
from keras import layers

from src.config import IMG_SHAPE, NUM_CLASSES, SEED


def _conv_bn_relu(x, filters: int, name: str, momentum: float = 0.9):
    """Conv2D -> BatchNormalization -> ReLU (bias is unnecessary before BN)."""
    x = layers.Conv2D(
        filters,
        kernel_size=(3, 3),
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name=f"{name}_conv",
    )(x)
    x = layers.BatchNormalization(momentum=momentum, name=f"{name}_bn")(x)
    x = layers.ReLU(name=f"{name}_relu")(x)
    return x


def build_baseline_cnn(num_classes: int = NUM_CLASSES, input_shape: tuple = IMG_SHAPE) -> keras.Model:
    """Config A: plain CNN (no augmentation / BatchNorm / Dropout)."""
    inputs = keras.Input(shape=input_shape, name="leaf_image")
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)

    for stage, filters in enumerate([32, 64, 128, 128], start=1):
        x = layers.Conv2D(
            filters,
            kernel_size=(3, 3),
            padding="same",
            activation="relu",
            kernel_initializer="he_normal",
            name=f"base_stage{stage}_conv",
        )(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), name=f"base_stage{stage}_pool")(x)

    x = layers.Flatten(name="base_flatten")(x)
    x = layers.Dense(256, activation="relu", kernel_initializer="he_normal", name="base_fc1")(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="PlantCNN_Baseline")


def add_augmentation_layers(x, seed: int = SEED):
    """Geometric and photometric augmentation active only during training."""
    x = layers.RandomFlip(mode="horizontal_and_vertical", seed=seed, name="aug_flip")(x)
    x = layers.RandomRotation(factor=0.08, fill_mode="reflect", seed=seed, name="aug_rotation")(x)
    x = layers.RandomTranslation(
        height_factor=0.08, width_factor=0.08, fill_mode="reflect", seed=seed, name="aug_translation"
    )(x)
    x = layers.RandomZoom(
        height_factor=0.10, width_factor=0.10, fill_mode="reflect", seed=seed, name="aug_zoom"
    )(x)
    x = layers.RandomContrast(factor=0.15, seed=seed, name="aug_contrast")(x)
    return x


def build_improved_cnn(num_classes: int = NUM_CLASSES, input_shape: tuple = IMG_SHAPE) -> keras.Model:
    """Config B: augmented, batch-normalised, regularised custom CNN."""
    inputs = keras.Input(shape=input_shape, name="leaf_image")
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)

    # On-the-fly augmentation: active during training, identity at inference.
    x = add_augmentation_layers(x)

    stage_dropout = {1: 0.10, 2: 0.10, 3: 0.20, 4: 0.20}
    for stage, filters in enumerate([32, 64, 128, 256], start=1):
        x = _conv_bn_relu(x, filters, name=f"imp_stage{stage}_conv1")
        x = _conv_bn_relu(x, filters, name=f"imp_stage{stage}_conv2")
        x = layers.MaxPooling2D(pool_size=(2, 2), name=f"imp_stage{stage}_pool")(x)
        x = layers.Dropout(stage_dropout[stage], name=f"imp_stage{stage}_drop")(x)

    # GlobalAveragePooling keeps spatial information compact and greatly reduces
    # parameters compared with Flatten.
    x = layers.GlobalAveragePooling2D(name="imp_gap")(x)
    x = layers.Dense(256, use_bias=False, kernel_initializer="he_normal", name="imp_fc1")(x)
    x = layers.BatchNormalization(momentum=0.9, name="imp_fc1_bn")(x)
    x = layers.ReLU(name="imp_fc1_relu")(x)
    x = layers.Dropout(0.40, name="imp_fc1_drop")(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="PlantCNN_Improved")


def build_model(config_key: str, num_classes: int = NUM_CLASSES, input_shape: tuple = IMG_SHAPE) -> keras.Model:
    if config_key == "baseline":
        return build_baseline_cnn(num_classes=num_classes, input_shape=input_shape)
    if config_key == "improved":
        return build_improved_cnn(num_classes=num_classes, input_shape=input_shape)
    raise ValueError(f"Unknown config_key: {config_key}")


def compile_model(model: keras.Model, learning_rate: float = 1e-3) -> keras.Model:
    """Compile with Adam, sparse categorical cross-entropy and useful metrics."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top3_accuracy"),
        ],
    )
    return model


def get_last_conv_layer_name(model: keras.Model) -> str:
    """Name of the last Conv2D layer (used by Grad-CAM in the Streamlit app)."""
    for layer in reversed(model.layers):
        if isinstance(layer, layers.Conv2D):
            return layer.name
    raise ValueError("No Conv2D layer found in the model.")


def _prod(shape) -> int:
    result = 1
    for dim in shape:
        if dim is None:
            continue
        result *= int(dim)
    return result


def count_parameters(model: keras.Model) -> dict:
    """Parameter counts with and without BatchNorm moving statistics."""
    trainable_params = int(sum(_prod(w.shape) for w in model.trainable_weights))
    non_trainable_params = int(sum(_prod(w.shape) for w in model.non_trainable_weights))
    total_params = trainable_params + non_trainable_params
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
        "approx_size_mb_float32": round(total_params * 4 / (1024 ** 2), 2),
    }
