"""Evaluate saved CNN configurations on the held-out test set.

Produces metrics, reports, confusion matrices, training-curve figures and the
model-comparison artefacts used by the Streamlit app and the PDF report.

Usage:
    python -m src.evaluate
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)
from tensorflow import keras

from src.config import (
    CLASS_NAMES,
    DATASET_DIR,
    IMG_SIZE,
    MODELS_DIR,
    NUM_CLASSES,
    RESULTS_DIR,
    SEED,
    TRAIN_CONFIGS,
    condition_name,
    crop_name,
    is_healthy,
    pretty_class_name,
)
from src.data import load_split_df, make_dataset

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "axes.edgecolor": "#cfd8dc",
        "grid.color": "#dfe6e9",
    }
)

COLORS = {
    "baseline": "#607d8b",
    "improved": "#2e7d32",
    "improved_light": "#a5d6a7",
    "train": "#1e88e5",
    "val": "#e65100",
    "healthy": "#2e7d32",
    "diseased": "#ef6c00",
    "grey": "#78909c",
}


def _savefig(fig, path: Path, tight: bool = True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.savefig(path, bbox_inches="tight", facecolor="white")
    else:
        fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_history_single(config_key: str, out_dir: Path, prefix: str = "") -> None:
    """Training curves for one configuration (``accuracy.png`` / ``loss.png``)."""
    hist = json.loads((RESULTS_DIR / f"history_{config_key}.json").read_text(encoding="utf-8"))
    epochs = np.arange(1, len(hist["accuracy"]) + 1)
    best_epoch = int(np.argmax(hist["val_accuracy"]) + 1)
    model_label = TRAIN_CONFIGS[config_key]["short_name"]

    # Accuracy
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(epochs, np.array(hist["accuracy"]) * 100, "-o", color=COLORS["train"], lw=2.2, ms=5, label="Training accuracy")
    ax.plot(epochs, np.array(hist["val_accuracy"]) * 100, "-s", color=COLORS["val"], lw=2.2, ms=5, label="Validation accuracy")
    ax.axvline(best_epoch, color=COLORS["improved"], ls="--", lw=1.4, alpha=0.9)
    ax.scatter([best_epoch], [hist["val_accuracy"][best_epoch - 1] * 100], s=110, color=COLORS["improved"], zorder=5, edgecolor="white")
    ax.annotate(
        f"Best checkpoint\nepoch {best_epoch}: {hist['val_accuracy'][best_epoch - 1] * 100:.2f}%",
        xy=(best_epoch, hist["val_accuracy"][best_epoch - 1] * 100),
        xytext=(8, -34),
        textcoords="offset points",
        fontsize=9,
        color="#1b5e20",
        bbox=dict(boxstyle="round,pad=0.35", fc="#e8f5e9", ec="#a5d6a7"),
    )
    ax.set_title(f"{model_label} - Training and Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(epochs)
    ax.set_ylim(max(0, min(min(hist["accuracy"]), min(hist["val_accuracy"])) * 100 - 4), 100.8)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    _savefig(fig, out_dir / f"{prefix}accuracy.png")

    # Loss
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(epochs, hist["loss"], "-o", color=COLORS["train"], lw=2.2, ms=5, label="Training loss")
    ax.plot(epochs, hist["val_loss"], "-s", color=COLORS["val"], lw=2.2, ms=5, label="Validation loss")
    ax.axvline(best_epoch, color=COLORS["improved"], ls="--", lw=1.4, alpha=0.9)
    ax.annotate(
        f"Best checkpoint (epoch {best_epoch})",
        xy=(best_epoch, hist["val_loss"][best_epoch - 1]),
        xytext=(8, 18),
        textcoords="offset points",
        fontsize=9,
        color="#1b5e20",
        bbox=dict(boxstyle="round,pad=0.35", fc="#e8f5e9", ec="#a5d6a7"),
    )
    ax.set_title(f"{model_label} - Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Sparse categorical cross-entropy loss")
    ax.set_xticks(epochs)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    _savefig(fig, out_dir / f"{prefix}loss.png")


def plot_comparison_curves(out_dir: Path) -> None:
    """Side-by-side training curves for Config A and Config B."""
    histories = {
        key: json.loads((RESULTS_DIR / f"history_{key}.json").read_text(encoding="utf-8"))
        for key in ["baseline", "improved"]
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1))

    for key, hist in histories.items():
        ep = np.arange(1, len(hist["accuracy"]) + 1)
        color = COLORS[key]
        lw = 2.4 if key == "improved" else 1.9
        axes[0].plot(ep, np.array(hist["accuracy"]) * 100, ls="--", lw=lw * 0.85, color=color, alpha=0.85,
                     label=f"{TRAIN_CONFIGS[key]['short_name']} - train")
        axes[0].plot(ep, np.array(hist["val_accuracy"]) * 100, ls="-", lw=lw, color=color, marker="o", ms=4,
                     label=f"{TRAIN_CONFIGS[key]['short_name']} - validation")
        axes[1].plot(ep, hist["loss"], ls="--", lw=lw * 0.85, color=color, alpha=0.85,
                     label=f"{TRAIN_CONFIGS[key]['short_name']} - train")
        axes[1].plot(ep, hist["val_loss"], ls="-", lw=lw, color=color, marker="o", ms=4,
                     label=f"{TRAIN_CONFIGS[key]['short_name']} - validation")

    axes[0].set_title("Accuracy: Config A (baseline) vs Config B (improved)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(fontsize=8.2, loc="lower right", frameon=True)
    axes[1].set_title("Loss: Config A (baseline) vs Config B (improved)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sparse categorical cross-entropy loss")
    axes[1].legend(fontsize=8.2, loc="upper right", frameon=True)
    for ax in axes:
        ax.set_xticks(range(1, max(len(h["accuracy"]) for h in histories.values()) + 1))
    fig.tight_layout()
    _savefig(fig, out_dir / "comparison_curves.png")


def _annotated_confusion(cm: np.ndarray, labels: list[str], title: str, out_path: Path, normalize: bool = True) -> None:
    """Draw a 38 x 38 confusion matrix with percentage annotations."""
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        mat = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        annot = np.empty(mat.shape, dtype=object)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                annot[i, j] = f"{mat[i, j] * 100:.0f}" if mat[i, j] >= 0.01 else ""
        cbar_label = "Proportion of true-class images (row-normalised)"
        fmt = ""
        vmax = 1.0
    else:
        mat = cm.astype(float)
        annot = np.empty(mat.shape, dtype=object)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                annot[i, j] = f"{int(cm[i, j])}" if cm[i, j] > 0 else ""
        cbar_label = "Number of test images"
        fmt = ""
        vmax = None

    fig, ax = plt.subplots(figsize=(21.5, 18.5))
    sns.heatmap(
        mat,
        annot=annot,
        fmt=fmt,
        cmap="Blues",
        vmin=0,
        vmax=vmax,
        linewidths=0.35,
        linecolor="#eceff1",
        cbar_kws={"label": cbar_label, "shrink": 0.78},
        annot_kws={"fontsize": 5.1},
        ax=ax,
    )
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=6.9)
    ax.set_yticklabels(labels, rotation=0, fontsize=7.3)
    ax.set_xlabel("Predicted class", fontsize=11, labelpad=10)
    ax.set_ylabel("True class", fontsize=11, labelpad=10)
    ax.set_title(title, fontsize=14.5, pad=14)
    fig.tight_layout()
    _savefig(fig, out_path, tight=False)


def plot_model_comparison(comparison_rows: list[dict], out_path: Path) -> None:
    metrics = ["Accuracy", "Macro precision", "Macro recall", "Macro F1", "Weighted F1"]
    row_map = {row["metric"]: row for row in comparison_rows}
    # comparison_rows already store percentage metrics on a 0-100 scale (add_row scale=100).
    base_vals = [row_map[m]["baseline"] for m in metrics]
    imp_vals = [row_map[m]["improved"] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10.6, 5.3))
    b1 = ax.bar(x - width / 2, base_vals, width, color=COLORS["baseline"], label="Config A - Baseline CNN")
    b2 = ax.bar(x + width / 2, imp_vals, width, color=COLORS["improved"], label="Config B - Improved CNN")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#263238")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylim(max(0, min(base_vals + imp_vals) - 6), 102.5)
    ax.set_ylabel("Score (%)")
    ax.set_title("Held-out test performance: Baseline CNN vs Improved CNN")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    _savefig(fig, out_path)


def plot_per_class_f1(per_class: pd.DataFrame, out_path: Path) -> None:
    df = per_class.sort_values("f1", ascending=True).reset_index(drop=True)
    colors = [COLORS["healthy"] if h else COLORS["diseased"] for h in df["healthy"]]
    fig, ax = plt.subplots(figsize=(10.8, 12.4))
    bars = ax.barh(np.arange(len(df)), df["f1"] * 100, color=colors, alpha=0.9, height=0.76)
    for i, (v, sup) in enumerate(zip(df["f1"] * 100, df["support"])):
        ax.text(min(v + 0.7, 100.3), i, f"{v:.1f}%  (n={int(sup)})", va="center", fontsize=7.8, color="#263238")
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["pretty_name"], fontsize=8.2)
    ax.set_xlim(max(0.0, df["f1"].min() * 100 - 4), 104.5)
    ax.set_xlabel("Test F1-score (%)")
    ax.axvline(df["f1"].mean() * 100, color="#37474f", ls="--", lw=1.2)
    ax.text(df["f1"].mean() * 100 - 0.5, len(df) - 2.0, f"Mean F1 = {df['f1'].mean() * 100:.2f}%", rotation=90,
            va="center", ha="right", fontsize=8.5, color="#37474f")
    ax.set_title("Improved CNN - per-class F1-score on the test set")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS["healthy"]), plt.Rectangle((0, 0), 1, 1, color=COLORS["diseased"])]
    ax.legend(handles, ["Healthy class", "Diseased class"], loc="lower right", frameon=True, fontsize=8.5)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    _savefig(fig, out_path)


def plot_sample_predictions(test_df: pd.DataFrame, probs: np.ndarray, out_path: Path, seed: int = SEED, n: int = 16) -> None:
    """Grid of correct and incorrect predictions from the test set."""
    y_true = test_df["label"].to_numpy()
    y_pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    rng = np.random.default_rng(seed)
    correct_idx = np.where(y_true == y_pred)[0]
    wrong_idx = np.where(y_true != y_pred)[0]
    n_wrong = min(len(wrong_idx), 5)
    n_correct = n - n_wrong
    chosen = np.concatenate([
        rng.choice(correct_idx, size=min(n_correct, len(correct_idx)), replace=False),
        rng.choice(wrong_idx, size=n_wrong, replace=False) if n_wrong else np.array([], dtype=int),
    ])
    rng.shuffle(chosen)

    cols = 4
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14.2, 3.55 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, idx in zip(axes, chosen):
        img = Image.open(DATASET_DIR / test_df.iloc[idx]["relative_path"]).convert("RGB")
        ax.imshow(img)
        true_label = pretty_class_name(CLASS_NAMES[y_true[idx]])
        pred_label = pretty_class_name(CLASS_NAMES[y_pred[idx]])
        ok = y_true[idx] == y_pred[idx]
        title_color = "#1b5e20" if ok else "#b71c1c"
        mark = "Correct" if ok else "Incorrect"
        ax.set_title(f"{mark}: True = {true_label}\nPred = {pred_label} ({conf[idx] * 100:.1f}%)", fontsize=8.6,
                     color=title_color, pad=6, fontweight="bold")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(title_color)
            spine.set_linewidth(2.0)
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f"Improved CNN - random test predictions ({len(chosen) - n_wrong} correct + {n_wrong} incorrect shown)",
        fontsize=13.5,
        fontweight="bold",
        y=1.005,
    )
    fig.tight_layout()
    _savefig(fig, out_path)


def evaluate_config(config_key: str, test_df: pd.DataFrame, test_ds) -> dict:
    model_path = MODELS_DIR / f"{config_key}_cnn.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    meta = json.loads((MODELS_DIR / f"{config_key}_metadata.json").read_text(encoding="utf-8"))

    keras.utils.set_random_seed(SEED)
    model = keras.models.load_model(model_path, compile=False)

    t0 = time.perf_counter()
    probs = model.predict(test_ds, verbose=0)
    infer_time = time.perf_counter() - t0

    y_true = test_df["label"].astype(int).to_numpy()
    y_pred = probs.argmax(axis=1)
    confidence = probs.max(axis=1)

    accuracy = accuracy_score(y_true, y_pred)
    top3 = top_k_accuracy_score(y_true, probs, k=3, labels=list(range(NUM_CLASSES)))
    precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    loss = float(tf.keras.losses.sparse_categorical_crossentropy(y_true, probs).numpy().mean())

    # Per-class metrics
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(NUM_CLASSES)), average=None, zero_division=0
    )
    per_class = pd.DataFrame(
        {
            "label": list(range(NUM_CLASSES)),
            "class_name": CLASS_NAMES,
            "pretty_name": [pretty_class_name(c) for c in CLASS_NAMES],
            "crop": [crop_name(c) for c in CLASS_NAMES],
            "condition": [condition_name(c) for c in CLASS_NAMES],
            "healthy": [is_healthy(c) for c in CLASS_NAMES],
            "precision": p_cls,
            "recall": r_cls,
            "f1": f1_cls,
            "support": sup_cls.astype(int),
        }
    )
    per_class.to_csv(RESULTS_DIR / f"per_class_metrics_{config_key}.csv", index=False)

    # Classification report text
    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=[pretty_class_name(c) for c in CLASS_NAMES],
        digits=4,
        zero_division=0,
    )
    (RESULTS_DIR / f"classification_report_{config_key}.txt").write_text(
        f"Classification report - {TRAIN_CONFIGS[config_key]['name']} (test set, n={len(y_true)})\n"
        + "=" * 100 + "\n" + report_text,
        encoding="utf-8",
    )

    # Confusion matrices
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(RESULTS_DIR / f"confusion_matrix_{config_key}.csv")

    # Top confusions
    rows = []
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i != j and cm[i, j] > 0:
                rows.append(
                    {
                        "true_class": CLASS_NAMES[i],
                        "true_label": pretty_class_name(CLASS_NAMES[i]),
                        "predicted_class": CLASS_NAMES[j],
                        "predicted_label": pretty_class_name(CLASS_NAMES[j]),
                        "count": int(cm[i, j]),
                        "percent_of_true_class": round(100.0 * cm[i, j] / max(cm[i].sum(), 1), 2),
                    }
                )
    top_confusions = pd.DataFrame(rows).sort_values(["count", "percent_of_true_class"], ascending=False).reset_index(drop=True)
    top_confusions.to_csv(RESULTS_DIR / f"top_confusions_{config_key}.csv", index=False)

    # Save predictions for transparency and sample selection
    pred_df = pd.DataFrame(
        {
            "relative_path": test_df["relative_path"],
            "true_label": y_true,
            "true_class": [CLASS_NAMES[i] for i in y_true],
            "pred_label": y_pred,
            "pred_class": [CLASS_NAMES[i] for i in y_pred],
            "confidence": confidence,
            "correct": (y_true == y_pred).astype(int),
            "top3_correct": [int(t in np.argsort(p)[-3:]) for t, p in zip(y_true, probs)],
        }
    )
    pred_df.to_csv(RESULTS_DIR / f"test_predictions_{config_key}.csv", index=False)

    metrics = {
        "config_key": config_key,
        "name": TRAIN_CONFIGS[config_key]["name"],
        "short_name": TRAIN_CONFIGS[config_key]["short_name"],
        "description": TRAIN_CONFIGS[config_key]["description"],
        "test_images": int(len(y_true)),
        "accuracy": float(accuracy),
        "top3_accuracy": float(top3),
        "precision_macro": float(precision_m),
        "recall_macro": float(recall_m),
        "f1_macro": float(f1_m),
        "precision_weighted": float(precision_w),
        "recall_weighted": float(recall_w),
        "f1_weighted": float(f1_w),
        "test_loss": float(loss),
        "macro_f1_healthy": float(per_class.loc[per_class["healthy"], "f1"].mean()),
        "macro_f1_diseased": float(per_class.loc[~per_class["healthy"], "f1"].mean()),
        "test_inference_time_sec": round(float(infer_time), 2),
        "ms_per_image": round(1000.0 * infer_time / len(y_true), 3),
        "epochs_requested": meta["epochs_requested"],
        "epochs_run": meta["epochs_run"],
        "best_epoch": meta["best_epoch"],
        "best_val_accuracy": meta["best_val_accuracy"],
        "best_val_loss": meta["best_val_loss"],
        "training_time_sec": meta["training_time_sec"],
        "training_time_min": meta["training_time_min"],
        "epoch_time_mean_sec": meta["epoch_time_mean_sec"],
        "batch_size": meta["batch_size"],
        "learning_rate": meta["learning_rate"],
        "optimizer": meta["optimizer"],
        "augmentation": meta["augmentation"],
        "batch_normalization": meta["batch_normalization"],
        "dropout": meta["dropout"],
        "early_stopping": meta["early_stopping"],
        "reduce_lr_on_plateau": meta["reduce_lr_on_plateau"],
        "total_params": meta["parameters"]["total_params"],
        "trainable_params": meta["parameters"]["trainable_params"],
        "approx_size_mb_float32": meta["parameters"]["approx_size_mb_float32"],
        "model_size_mb": meta.get("model_size_mb", round(model_path.stat().st_size / (1024 ** 2), 2)),
        "training_device": meta["runtime"]["training_device"],
        "tensorflow_version": meta["runtime"]["tensorflow"],
        "keras_version": meta["runtime"]["keras"],
        "mean_confidence": float(np.mean(confidence)),
        "num_errors": int(np.sum(y_true != y_pred)),
    }

    # Plots that belong to one config
    if config_key == "improved":
        _annotated_confusion(
            cm,
            [pretty_class_name(c) for c in CLASS_NAMES],
            f"Improved CNN - row-normalised confusion matrix (test set, n={len(y_true)}, accuracy={accuracy * 100:.2f}%)",
            RESULTS_DIR / "confusion_matrix.png",
            normalize=True,
        )
        _annotated_confusion(
            cm,
            [pretty_class_name(c) for c in CLASS_NAMES],
            f"Improved CNN - confusion matrix counts (test set, n={len(y_true)})",
            RESULTS_DIR / "confusion_matrix_counts.png",
            normalize=False,
        )
    else:
        _annotated_confusion(
            cm,
            [pretty_class_name(c) for c in CLASS_NAMES],
            f"Baseline CNN - row-normalised confusion matrix (test set, n={len(y_true)}, accuracy={accuracy * 100:.2f}%)",
            RESULTS_DIR / "confusion_matrix_baseline.png",
            normalize=True,
        )

    print(
        f"{config_key:>8}: acc={accuracy:.4f} | top3={top3:.4f} | P_macro={precision_m:.4f} | "
        f"R_macro={recall_m:.4f} | F1_macro={f1_m:.4f} | F1_weighted={f1_w:.4f} | errors={metrics['num_errors']}"
    )
    return metrics, per_class, top_confusions, probs


def run_evaluation(configs: list[str] | None = None) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    configs = configs or ["baseline", "improved"]
    test_df = load_split_df("test")
    test_ds = make_dataset("test", training=False, batch_size=64)
    print(f"Evaluating on held-out test set: {len(test_df):,} images, {NUM_CLASSES} classes.")

    all_metrics: dict[str, dict] = {}
    per_class_tables = {}
    top_confusions = {}
    probs_by_config = {}
    for key in configs:
        metrics, per_class, confusions, probs = evaluate_config(key, test_df, test_ds)
        all_metrics[key] = metrics
        per_class_tables[key] = per_class
        top_confusions[key] = confusions
        probs_by_config[key] = probs

    # ------------------------------------------------------------------
    # Comparison table
    # ------------------------------------------------------------------
    comparison_rows = []
    if "baseline" in all_metrics and "improved" in all_metrics:
        b, i = all_metrics["baseline"], all_metrics["improved"]

        def add_row(metric, key, scale=1.0, unit="%", higher_is_better=True, fmt="{:.2f}"):
            bv, iv = b[key] * scale, i[key] * scale
            comparison_rows.append(
                {
                    "metric": metric,
                    "key": key,
                    "unit": unit,
                    "baseline": bv,
                    "improved": iv,
                    "delta": iv - bv,
                    "relative_change_pct": ((iv - bv) / bv * 100.0) if bv else float("nan"),
                    "higher_is_better": higher_is_better,
                    "winner": "Improved CNN" if ((iv > bv) == higher_is_better and iv != bv) else ("Baseline CNN" if bv != iv else "Tie"),
                }
            )

        add_row("Accuracy", "accuracy", 100)
        add_row("Top-3 accuracy", "top3_accuracy", 100)
        add_row("Macro precision", "precision_macro", 100)
        add_row("Macro recall", "recall_macro", 100)
        add_row("Macro F1", "f1_macro", 100)
        add_row("Weighted precision", "precision_weighted", 100)
        add_row("Weighted recall", "recall_weighted", 100)
        add_row("Weighted F1", "f1_weighted", 100)
        add_row("Test loss", "test_loss", 1.0, unit="", higher_is_better=False, fmt="{:.4f}")
        add_row("Training time (s)", "training_time_sec", 1.0, unit="s", higher_is_better=False, fmt="{:.1f}")
        add_row("Training time (min)", "training_time_min", 1.0, unit="min", higher_is_better=False, fmt="{:.2f}")
        add_row("Epochs run", "epochs_run", 1.0, unit="", higher_is_better=False, fmt="{:.0f}")
        add_row("Total parameters", "total_params", 1.0, unit="", higher_is_better=False, fmt="{:,.0f}")
        add_row("Model size (MB)", "model_size_mb", 1.0, unit="MB", higher_is_better=False, fmt="{:.2f}")
        add_row("Training time per epoch (s)", "epoch_time_mean_sec", 1.0, unit="s", higher_is_better=False, fmt="{:.1f}")
        # Fix relative change for count-based metrics where a simple % can mislead.
        for row in comparison_rows:
            if row["key"] in {"total_params", "model_size_mb", "epochs_run", "training_time_sec", "training_time_min", "epoch_time_mean_sec"}:
                row["relative_change_pct"] = ((row["improved"] - row["baseline"]) / row["baseline"] * 100.0) if row["baseline"] else float("nan")
        comp_df = pd.DataFrame(comparison_rows)
        comp_df.to_csv(RESULTS_DIR / "comparison_table.csv", index=False)
    else:
        comp_df = pd.DataFrame()

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    for key in configs:
        if (RESULTS_DIR / f"history_{key}.json").exists():
            prefix = "" if key == "improved" else f"{key}_"
            plot_history_single(key, RESULTS_DIR, prefix=prefix)
    if "baseline" in all_metrics and "improved" in all_metrics:
        plot_comparison_curves(RESULTS_DIR)
        plot_model_comparison(comparison_rows, RESULTS_DIR / "model_comparison.png")
        plot_per_class_f1(per_class_tables["improved"], RESULTS_DIR / "per_class_f1.png")
        plot_sample_predictions(test_df, probs_by_config["improved"], RESULTS_DIR / "sample_predictions.png")
        top_confusions["improved"].head(30).to_csv(RESULTS_DIR / "top_confusions.csv", index=False)

    # Save final metrics bundle
    test_groups = int(test_df["leaf_group"].nunique())
    bundle = {
        "project": {
            "title": "Plant Leaf Disease Classification",
            "project_id": "CNN-01",
            "student": "Haroon Ajmal Khan Afridi",
            "registration_no": "15181",
            "course": "CSC-342(L) Artificial Neural Networks and Deep Learning",
        },
        "test_set": {
            "images": int(len(test_df)),
            "classes": NUM_CLASSES,
            "leaf_groups": test_groups,
            "note": "Grouped, stratified 70/15/15 split; no leaf group appears in more than one split.",
        },
        "configs": all_metrics,
        "comparison": comparison_rows,
        "best_config": "improved" if "improved" in all_metrics else configs[0],
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    # Human-readable comparison summary
    if comparison_rows:
        lines = ["Model comparison - held-out test set", "=" * 92]
        lines.append(f"{'Metric':<32}{'Baseline CNN':>19}{'Improved CNN':>19}{'Delta':>18}")
        lines.append("-" * 92)
        for row in comparison_rows:
            fmt = "{:,.0f}" if row["unit"] in {"", "MB", "s", "min"} and row["key"] in {"total_params", "epochs_run"} else "{:,.2f}"
            delta_unit = row["unit"]
            sign = "+" if row["delta"] >= 0 else ""
            lines.append(
                f"{row['metric']:<32}{fmt.format(row['baseline']):>19}{fmt.format(row['improved']):>19}"
                f"{(sign + fmt.format(row['delta']) + ' ' + delta_unit):>18}"
            )
        lines.append("")
        lines.append(f"Best configuration: {bundle['best_config']} (Config B - Improved CNN)")
        (RESULTS_DIR / "comparison_summary.txt").write_text("\n".join(lines), encoding="utf-8")
        print("\n" + "\n".join(lines))

    print("\nEvaluation complete. Artefacts written to", RESULTS_DIR)
    return bundle


def main():
    parser = argparse.ArgumentParser(description="Evaluate saved models on the PlantVillage test split.")
    parser.add_argument("--configs", nargs="+", choices=["baseline", "improved"], default=["baseline", "improved"])
    args = parser.parse_args()
    run_evaluation(args.configs)


if __name__ == "__main__":
    main()
