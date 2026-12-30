"""Train Config A (baseline) and Config B (improved) custom CNNs.

Usage:
    python -m src.train --config both
    python -m src.train --config baseline
    python -m src.train --config improved
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.config import (
    DEPLOY_MODEL_NAME,
    IMG_SHAPE,
    MODELS_DIR,
    NUM_CLASSES,
    RESULTS_DIR,
    SEED,
    TRAIN_CONFIGS,
)
from src.data import load_split_df, make_dataset
from src.models import build_model, compile_model, count_parameters


def configure_runtime(seed: int = SEED) -> dict:
    """Set seeds, enable memory growth and mixed precision on available GPUs."""
    import os

    keras.utils.set_random_seed(seed)
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass  # Already initialised

    # Mixed float16/bfloat16 speeds up convolution-heavy training on tensor-core
    # GPUs and reduces memory use. The output layer and BN layers remain float32.
    # Set PLANT_MIXED_PRECISION=0 to force pure float32.
    policy_name = "float32"
    use_mp = os.environ.get("PLANT_MIXED_PRECISION", "1") not in {"0", "false", "False", ""}
    if gpus and use_mp:
        try:
            keras.mixed_precision.set_global_policy("mixed_float16")
            policy_name = "mixed_float16"
        except Exception:
            keras.mixed_precision.set_global_policy("float32")
            policy_name = "float32"

    device = "CPU"
    if gpus:
        try:
            device = f"GPU ({tf.test.gpu_device_name() or gpus[0].name})"
        except Exception:
            device = "GPU"
    return {
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "devices": [d.device_type for d in tf.config.list_physical_devices()],
        "training_device": device,
        "gpu_devices": [g.name for g in gpus],
        "mixed_precision": policy_name,
    }


class EpochTimer(keras.callbacks.Callback):
    """Records wall-clock seconds spent in every training epoch."""

    def __init__(self):
        super().__init__()
        self.epoch_times: list[float] = []
        self._start = 0.0

    def on_epoch_begin(self, epoch, logs=None):
        self._start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.epoch_times.append(time.perf_counter() - self._start)


def run_training(
    config_key: str,
    epochs: int | None = None,
    verbose: int = 2,
    save_deploy: bool = True,
) -> dict:
    """Train one configuration, save the best checkpoint and metadata."""
    if config_key not in TRAIN_CONFIGS:
        raise ValueError(f"Unknown config: {config_key}")

    cfg = dict(TRAIN_CONFIGS[config_key])
    if epochs is not None:
        cfg["epochs"] = int(epochs)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    runtime = configure_runtime(SEED)
    print(f"\n{'=' * 78}\nTraining {cfg['name']} ({config_key})\n{'=' * 78}")
    print(f"TensorFlow {runtime['tensorflow']} | Keras {runtime['keras']} | device: {runtime['training_device']}")
    print(f"Input shape: {IMG_SHAPE} | classes: {NUM_CLASSES} | seed: {SEED}")

    t0 = time.perf_counter()
    train_df = load_split_df("train")
    val_df = load_split_df("val")
    train_ds = make_dataset("train", training=True, batch_size=cfg["batch_size"], seed=SEED)
    val_ds = make_dataset("val", training=False, batch_size=cfg["batch_size"], seed=SEED)
    pipeline_time = time.perf_counter() - t0
    print(f"Training images: {len(train_df)} | Validation images: {len(val_df)} | Batch size: {cfg['batch_size']}")

    model = build_model(config_key, num_classes=NUM_CLASSES, input_shape=IMG_SHAPE)
    compile_model(model, learning_rate=cfg["learning_rate"])
    params = count_parameters(model)
    print(f"Total parameters: {params['total_params']:,} | Trainable: {params['trainable_params']:,}")

    checkpoint_path = MODELS_DIR / f"{config_key}_cnn.keras"
    history_csv = RESULTS_DIR / f"history_{config_key}.csv"
    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            save_weights_only=False,
            verbose=0,
        ),
        keras.callbacks.CSVLogger(str(history_csv), separator=",", append=False),
        EpochTimer(),
    ]
    if cfg["reduce_lr"]:
        callbacks.append(
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-6,
                verbose=1,
            )
        )
    if cfg["early_stopping"]:
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                mode="max",
                patience=5,
                min_delta=1e-4,
                restore_best_weights=True,
                verbose=1,
            )
        )

    timer = next(cb for cb in callbacks if isinstance(cb, EpochTimer))

    fit_start = time.perf_counter()
    history_obj = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg["epochs"],
        callbacks=callbacks,
        verbose=verbose,
    )
    fit_time = time.perf_counter() - fit_start

    history = {k: [float(v) for v in values] for k, values in history_obj.history.items()}
    history["epoch_time_s"] = [float(v) for v in timer.epoch_times]
    epochs_run = len(history["accuracy"])
    best_epoch = int(np.argmax(history["val_accuracy"]) + 1)
    best_val_acc = float(max(history["val_accuracy"]))
    best_val_loss = float(history["val_loss"][best_epoch - 1])

    # Reload the best validation checkpoint: this is the model we evaluate/deploy.
    best_model = keras.models.load_model(checkpoint_path, compile=False)
    best_model.save(checkpoint_path)  # re-save with the best weights only

    with open(RESULTS_DIR / f"history_{config_key}.json", "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)

    metadata = {
        "config_key": config_key,
        "name": cfg["name"],
        "short_name": cfg["short_name"],
        "description": cfg["description"],
        "epochs_requested": cfg["epochs"],
        "epochs_run": epochs_run,
        "early_stopped": bool(epochs_run < cfg["epochs"]),
        "best_epoch": best_epoch,
        "best_val_accuracy": round(best_val_acc, 6),
        "best_val_loss": round(best_val_loss, 6),
        "final_train_accuracy": round(history["accuracy"][-1], 6),
        "final_val_accuracy": round(history["val_accuracy"][-1], 6),
        "final_train_loss": round(history["loss"][-1], 6),
        "final_val_loss": round(history["val_loss"][-1], 6),
        "training_time_sec": round(fit_time, 2),
        "training_time_min": round(fit_time / 60.0, 2),
        "data_pipeline_build_sec": round(pipeline_time, 2),
        "epoch_time_mean_sec": round(float(np.mean(timer.epoch_times)), 2),
        "batch_size": cfg["batch_size"],
        "learning_rate": cfg["learning_rate"],
        "optimizer": cfg["optimizer"],
        "loss": "SparseCategoricalCrossentropy",
        "augmentation": cfg["augmentation"],
        "batch_normalization": cfg["batch_normalization"],
        "early_stopping": cfg["early_stopping"],
        "reduce_lr_on_plateau": cfg["reduce_lr"],
        "dropout": cfg["dropout"],
        "input_shape": list(IMG_SHAPE),
        "num_classes": NUM_CLASSES,
        "train_images": int(len(train_df)),
        "val_images": int(len(val_df)),
        "parameters": params,
        "model_file": checkpoint_path.name,
        "model_size_mb": round(checkpoint_path.stat().st_size / (1024 ** 2), 2),
        "runtime": runtime,
        "seed": SEED,
    }
    with open(MODELS_DIR / f"{config_key}_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    if config_key == "improved" and save_deploy:
        deploy_path = MODELS_DIR / DEPLOY_MODEL_NAME
        shutil.copy2(checkpoint_path, deploy_path)
        deploy_meta = dict(metadata)
        deploy_meta["model_file"] = DEPLOY_MODEL_NAME
        deploy_meta["deployed_model"] = True
        with open(MODELS_DIR / "deploy_metadata.json", "w", encoding="utf-8") as fh:
            json.dump(deploy_meta, fh, indent=2)
        print(f"Deployment model copied to {deploy_path}")

    print(
        f"\nFinished {cfg['name']}: epochs run={epochs_run}, best epoch={best_epoch}, "
        f"best val accuracy={best_val_acc:.4%}, training time={fit_time:.1f}s"
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Train custom CNN configurations for PlantVillage.")
    parser.add_argument("--config", choices=["baseline", "improved", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override (for quick tests).")
    parser.add_argument("--verbose", type=int, default=2)
    parser.add_argument("--no-deploy-copy", action="store_true")
    args = parser.parse_args()

    keys = ["baseline", "improved"] if args.config == "both" else [args.config]
    for key in keys:
        run_training(key, epochs=args.epochs, verbose=args.verbose, save_deploy=not args.no_deploy_copy)


if __name__ == "__main__":
    main()
