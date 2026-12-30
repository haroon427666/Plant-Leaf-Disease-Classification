"""Export layer tables and architecture diagrams for the report / Streamlit app.

Outputs:
    docs/baseline_layers.csv, docs/improved_layers.csv
    docs/model_summary_baseline.txt, docs/model_summary_improved.txt
    docs/architecture_baseline.png, docs/architecture_improved.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DOCS_DIR, IMG_SHAPE, NUM_CLASSES  # noqa: E402
from src.models import build_model, count_parameters  # noqa: E402

PALETTE = {
    "input": ("#e3f2fd", "#1565c0"),
    "prep": ("#e8f5e9", "#2e7d32"),
    "aug": ("#fff8e1", "#b26a00"),
    "conv": ("#e8f5e9", "#2e7d32"),
    "block": ("#f1f8e9", "#558b2f"),
    "pool": ("#e0f2f1", "#00695c"),
    "head": ("#ede7f6", "#4527a0"),
    "out": ("#ffebee", "#c62828"),
    "base": ("#eceff1", "#455a64"),
}


def export_layers(config_key: str) -> pd.DataFrame:
    model = build_model(config_key, num_classes=NUM_CLASSES, input_shape=IMG_SHAPE)
    rows = []
    for i, layer in enumerate(model.layers, start=1):
        try:
            out_shape = tuple(int(d) if d is not None else None for d in layer.output.shape)
            out_txt = " × ".join(str(d) for d in out_shape[1:]) if len(out_shape) > 1 else str(out_shape)
        except Exception:
            out_txt = ""
        rows.append(
            {
                "#": i,
                "Layer": layer.name,
                "Type": layer.__class__.__name__,
                "Output shape": out_txt,
                "Parameters": int(layer.count_params()),
                "Trainable": "Yes" if layer.trainable_weights else "No",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(DOCS_DIR / f"{config_key}_layers.csv", index=False)

    params = count_parameters(model)
    summary_lines = [
        f"Model: {model.name}",
        f"Total parameters: {params['total_params']:,}",
        f"Trainable parameters: {params['trainable_params']:,}",
        f"Non-trainable parameters: {params['non_trainable_params']:,}",
        "",
        df.to_string(index=False),
    ]
    (DOCS_DIR / f"model_summary_{config_key}.txt").write_text("\n".join(summary_lines), encoding="utf-8")
    return df


def _box(ax, x, y, w, h, title, subtitle="", kind="conv", title_size=9.5, sub_size=7.8, radius=0.035):
    fc, ec = PALETTE[kind]
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        linewidth=1.4,
        edgecolor=ec,
        facecolor=fc,
        zorder=2,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x, y + h * 0.16, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color="#1b2a20", zorder=3)
        ax.text(x, y - h * 0.21, subtitle, ha="center", va="center", fontsize=sub_size, color="#415348", zorder=3, linespacing=1.25)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color="#1b2a20", zorder=3)


def _arrow(ax, x1, y1, x2, y2, color="#607d8b", lw=1.6, style="-|>"):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        mutation_scale=11,
        linewidth=lw,
        color=color,
        zorder=1,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(arr)


def draw_improved(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 13.4), dpi=170)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 20)
    ax.axis("off")

    ax.text(5, 19.55, "Config B — Improved CNN Architecture", ha="center", fontsize=16.5, fontweight="bold", color="#0f2e1d")
    ax.text(
        5,
        19.18,
        "Custom VGG-style CNN trained from scratch · input 128 × 128 × 3 · 4 stages × (2 Conv-BN-ReLU) + MaxPool + Dropout",
        ha="center",
        fontsize=8.9,
        color="#54685a",
    )

    cx = 3.55  # main column centre
    side_x = 8.05
    w, h = 4.75, 0.72

    # Input + prep
    _box(ax, cx, 18.35, w, h, "Input leaf image", "128 × 128 × 3 RGB · pixel values [0, 255]", "input")
    _box(ax, cx, 17.35, w * 0.74, 0.56, "Rescaling (1/255)", "pixels → [0, 1]", "prep", title_size=8.8, sub_size=7.2)
    _arrow(ax, cx, 17.99, cx, 17.64)

    # Augmentation
    aug_y = 16.3
    _box(
        ax,
        cx,
        aug_y,
        w,
        0.86,
        "Data augmentation — training only",
        "RandomFlip H+V · Rotation ±28.8° · Translation ±8%\nZoom ±10% · Contrast ±15%",
        "aug",
        title_size=9.2,
        sub_size=7.3,
    )
    _arrow(ax, cx, 17.07, cx, aug_y + 0.44)
    ax.text(side_x, aug_y + 0.12, "Active during training;\nidentity at inference", fontsize=7.6, color="#8a5a00", ha="center", va="center", style="italic")
    ax.text(side_x, aug_y - 0.22, "5 Keras preprocessing layers\ninside the model", fontsize=7.2, color="#7c6a4a", ha="center", va="center")

    # Stages
    stages = [
        ("Stage 1", "32 filters", "Conv3×3-BN-ReLU ×2 → MaxPool2×2 → Dropout 0.10", "64 × 64 × 32", "9,920"),
        ("Stage 2", "64 filters", "Conv3×3-BN-ReLU ×2 → MaxPool2×2 → Dropout 0.10", "32 × 32 × 64", "55,872"),
        ("Stage 3", "128 filters", "Conv3×3-BN-ReLU ×2 → MaxPool2×2 → Dropout 0.20", "16 × 16 × 128", "222,080"),
        ("Stage 4", "256 filters", "Conv3×3-BN-ReLU ×2 → MaxPool2×2 → Dropout 0.20", "8 × 8 × 256", "886,016"),
    ]
    y = 14.75
    step = 1.42
    prev_bottom = aug_y - 0.43
    for i, (name, filt, desc, shape, _) in enumerate(stages):
        fc, ec = PALETTE["block"]
        box_h = 0.92
        _box(ax, cx, y, w, box_h, f"{name} — {filt}", desc, "block", title_size=9.7, sub_size=7.45)
        _arrow(ax, cx, prev_bottom, cx, y + box_h / 2, color="#558b2f")
        # side annotations
        _box(ax, side_x, y + 0.16, 2.85, 0.42, f"Feature map  {shape}", "", "pool", title_size=8.1, radius=0.03)
        ax.text(side_x, y - 0.25, f"Conv ×2 (3×3, 'same'), BN momentum 0.9", fontsize=6.9, color="#5a6c60", ha="center", va="center")
        prev_bottom = y - box_h / 2
        y -= step

    # GAP
    gap_y = prev_bottom - 0.55
    _box(ax, cx, gap_y, w * 0.82, 0.62, "GlobalAveragePooling2D", "8 × 8 × 256  →  256-d vector", "pool", title_size=9.3, sub_size=7.3)
    _arrow(ax, cx, prev_bottom, cx, gap_y + 0.31, color="#00695c")

    # Dense head
    head_y = gap_y - 0.95
    _box(ax, cx, head_y, w * 0.9, 0.84, "Dense 256 + BatchNorm + ReLU", "Dropout 0.40 · regularised classifier", "head", title_size=9.2, sub_size=7.3)
    _arrow(ax, cx, gap_y - 0.31, cx, head_y + 0.42, color="#4527a0")

    out_y = head_y - 0.93
    _box(ax, cx, out_y, w * 0.9, 0.66, "Dense 38 + Softmax", "probability over 38 PlantVillage classes", "out", title_size=9.4, sub_size=7.3)
    _arrow(ax, cx, head_y - 0.42, cx, out_y + 0.33, color="#c62828")

    # Caption footer
    ax.text(
        5,
        0.55,
        "Conv2D: 3×3 kernels, 'same' padding, He-normal initialisation  ·  BatchNormalization momentum 0.9  ·  Dropout rates 0.10 / 0.10 / 0.20 / 0.20 / 0.40\n"
        "Trained from scratch with Adam (lr = 0.001), sparse categorical cross-entropy, batch size 64, up to 20 epochs (EarlyStopping patience 5, ReduceLROnPlateau patience 2).",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#4c5e52",
        linespacing=1.45,
    )

    fig.tight_layout(pad=0.35)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def draw_baseline(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.0, 11.2), dpi=170)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 17)
    ax.axis("off")

    ax.text(5, 16.55, "Config A — Baseline CNN Architecture", ha="center", fontsize=16.5, fontweight="bold", color="#0f2e1d")
    ax.text(
        5,
        16.18,
        "Plain four-block Conv + MaxPool CNN used as the reference configuration (no augmentation, no BatchNorm, no Dropout)",
        ha="center",
        fontsize=8.8,
        color="#54685a",
    )

    cx, side_x = 3.55, 8.05
    w, h = 4.75, 0.72
    _box(ax, cx, 15.35, w, h, "Input leaf image", "128 × 128 × 3 RGB · pixel values [0, 255]", "input")
    _box(ax, cx, 14.4, w * 0.74, 0.56, "Rescaling (1/255)", "pixels → [0, 1]", "prep", title_size=8.8, sub_size=7.2)
    _arrow(ax, cx, 14.99, cx, 14.68)

    stages = [
        ("Block 1", "Conv2D 32 filters, 3×3 + ReLU → MaxPool 2×2", "64 × 64 × 32"),
        ("Block 2", "Conv2D 64 filters, 3×3 + ReLU → MaxPool 2×2", "32 × 32 × 64"),
        ("Block 3", "Conv2D 128 filters, 3×3 + ReLU → MaxPool 2×2", "16 × 16 × 128"),
        ("Block 4", "Conv2D 128 filters, 3×3 + ReLU → MaxPool 2×2", "8 × 8 × 128"),
    ]
    y = 13.05
    prev_bottom = 14.12
    for i, (name, desc, shape) in enumerate(stages):
        _box(ax, cx, y, w, 0.84, name, desc, "base", title_size=9.8, sub_size=7.5)
        _arrow(ax, cx, prev_bottom, cx, y + 0.42, color="#455a64")
        _box(ax, side_x, y + 0.13, 2.8, 0.42, f"Feature map  {shape}", "", "pool", title_size=8.1, radius=0.03)
        ax.text(side_x, y - 0.27, "No BN · no Dropout · no augmentation", fontsize=6.9, color="#6a7a80", ha="center", va="center")
        prev_bottom = y - 0.42
        y -= 1.28

    flat_y = prev_bottom - 0.58
    _box(ax, cx, flat_y, w * 0.86, 0.64, "Flatten", "8 × 8 × 128  →  8,192-d vector", "base", title_size=9.3, sub_size=7.3)
    _arrow(ax, cx, prev_bottom, cx, flat_y + 0.32)

    fc_y = flat_y - 0.95
    _box(ax, cx, fc_y, w * 0.9, 0.66, "Dense 256 + ReLU", "2,097,408 parameters (he_normal)", "head", title_size=9.3, sub_size=7.3)
    _arrow(ax, cx, flat_y - 0.32, cx, fc_y + 0.33, color="#4527a0")

    out_y = fc_y - 0.9
    _box(ax, cx, out_y, w * 0.9, 0.66, "Dense 38 + Softmax", "probability over 38 PlantVillage classes", "out", title_size=9.4, sub_size=7.3)
    _arrow(ax, cx, fc_y - 0.33, cx, out_y + 0.33, color="#c62828")

    ax.text(
        5,
        0.55,
        "Reference configuration: Adam (lr = 0.001), sparse categorical cross-entropy, batch size 64, 15 epochs, ModelCheckpoint (best val_accuracy) only.\n"
        "Large trainable Dense layer after Flatten (≈2.11 M parameters in the classifier alone) tends to overfit without regularisation.",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#4c5e52",
        linespacing=1.45,
    )

    fig.tight_layout(pad=0.35)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for key in ["baseline", "improved"]:
        df = export_layers(key)
        print(f"{key}: {len(df)} layers, {df['Parameters'].sum():,} parameters (incl. BN moving stats)")
    draw_baseline(DOCS_DIR / "architecture_baseline.png")
    draw_improved(DOCS_DIR / "architecture_improved.png")
    print("Architecture diagrams written to", DOCS_DIR)


if __name__ == "__main__":
    main()
