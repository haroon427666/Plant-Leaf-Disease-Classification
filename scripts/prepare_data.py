"""Build the leakage-free 70/15/15 split manifest and dataset audit artefacts.

Run after downloading the PlantVillage color images and metadata:

    python scripts/prepare_data.py

Inputs (inside ``dataset/``):
    raw/color/<class_name>/*.JPG
    metadata/leaf-map.json
    metadata/color_train.txt
    metadata/color_test.txt

Outputs:
    splits/train.csv, val.csv, test.csv, split_summary.csv
    dataset_information.txt
    ../results/class_distribution.png
    ../results/dataset_samples.png
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CLASS_NAMES,
    CLASS_TO_INDEX,
    DATASET_DIR,
    RAW_COLOR_DIR,
    RESULTS_DIR,
    SEED,
    SPLITS_DIR,
    condition_name,
    crop_name,
    is_healthy,
    pretty_class_name,
)
from src.data import (  # noqa: E402
    assign_groups_to_splits,
    build_leaf_groups,
    load_split_df,
    write_split_manifests,
)

METADATA_DIR = DATASET_DIR / "metadata"
COLORS = {"train": "#2e7d32", "val": "#f9a825", "test": "#00897b"}


def verify_source_files() -> list[str]:
    """Enumerate every colour image.

    The official Hugging Face mirror ships ``color_train.txt`` / ``color_test.txt``
    file lists; if they are not present (for example when using a plain clone of
    the GitHub repository) the same images are discovered by scanning
    ``dataset/raw/color``.
    """
    paths: list[str] = []
    list_files = [METADATA_DIR / "color_train.txt", METADATA_DIR / "color_test.txt"]
    if all(p.exists() for p in list_files):
        for fpath in list_files:
            with open(fpath, encoding="utf-8") as fh:
                paths.extend(line.strip() for line in fh if line.strip())
        paths = [p.replace("\\", "/") for p in dict.fromkeys(paths) if "raw/color/" in p.replace("\\", "/")]
        return paths

    if not RAW_COLOR_DIR.exists():
        raise FileNotFoundError(f"Colour image directory not found: {RAW_COLOR_DIR}")
    for class_dir in sorted(RAW_COLOR_DIR.iterdir()):
        if not class_dir.is_dir() or class_dir.name not in CLASS_TO_INDEX:
            continue
        for img_path in sorted(class_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                paths.append(f"raw/color/{class_dir.name}/{img_path.name}")
    if not paths:
        raise FileNotFoundError(f"No images found under {RAW_COLOR_DIR}")
    return paths


def audit_images(paths: list[str]) -> dict:
    """Verify every manifest image is readable and collect dimensions/modes."""
    sizes = Counter()
    modes = Counter()
    unreadable = []
    for rel in paths:
        fpath = DATASET_DIR / rel
        try:
            with Image.open(fpath) as img:
                sizes[img.size] += 1
                modes[img.mode] += 1
        except (FileNotFoundError, UnidentifiedImageError, OSError):
            unreadable.append(rel)
    return {"sizes": sizes, "modes": modes, "unreadable": unreadable}


def plot_class_distribution(summary: pd.DataFrame, out_path: Path) -> None:
    labels = [pretty_class_name(c) for c in summary["class_name"]]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(12.5, 13.5), dpi=160)
    train = summary["train_images"].to_numpy()
    val = summary["val_images"].to_numpy()
    test = summary["test_images"].to_numpy()

    ax.barh(y, train, color=COLORS["train"], label="Train (70%)", height=0.78)
    ax.barh(y, val, left=train, color=COLORS["val"], label="Validation (15%)", height=0.78)
    ax.barh(y, test, left=train + val, color=COLORS["test"], label="Test (15%)", height=0.78)

    for i, total in enumerate(train + val + test):
        ax.text(total + 45, i, f"{int(total):,}", va="center", fontsize=8.3, color="#263238")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Number of leaf images", fontsize=11)
    ax.set_title("PlantVillage class distribution after grouped 70 / 15 / 15 split", fontsize=13.5, pad=14, fontweight="bold")
    ax.set_xlim(0, max(train + val + test) * 1.13)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_samples(selected: list[dict], out_path: Path, cols: int = 4) -> None:
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13.2, 3.1 * rows), dpi=150)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, item in zip(axes, selected):
        img = Image.open(DATASET_DIR / item["relative_path"]).convert("RGB")
        ax.imshow(img)
        healthy = is_healthy(item["class_name"])
        badge = "HEALTHY" if healthy else "DISEASED"
        color = "#1b5e20" if healthy else "#b71c1c"
        ax.set_title(f"{pretty_class_name(item['class_name'])}\n{badge}", fontsize=9.2, color=color, pad=5, fontweight="bold")
    fig.suptitle("Sample PlantVillage leaf images (256 x 256 RGB)", fontsize=13.5, fontweight="bold", y=1.005)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading metadata ...")
    leaf_map_path = METADATA_DIR / "leaf-map.json"
    if not leaf_map_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {leaf_map_path}")
    with open(leaf_map_path, encoding="utf-8") as fh:
        leaf_map = {k.strip().lower(): v for k, v in json.load(fh).items()}

    rel_paths = verify_source_files()
    print(f"Colour image files discovered: {len(rel_paths):,}.")
    missing = [p for p in rel_paths if not (DATASET_DIR / p).exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing):,} images are missing on disk (e.g. {missing[:3]}). "
            "Run scripts/download_dataset.py first."
        )

    print("Building physical-leaf groups using leaf-map.json ...")
    groups = build_leaf_groups(rel_paths, leaf_map)
    n_groups = sum(len(v) for v in groups.values())
    print(f"Leaf groups: {n_groups:,}")

    print("Assigning leaf groups to stratified 70/15/15 splits ...")
    splits = assign_groups_to_splits(groups, seed=SEED)
    summary = write_split_manifests(splits)
    summary.to_csv(SPLITS_DIR / "split_summary.csv", index=False)

    train_df, val_df, test_df = (load_split_df(s) for s in ["train", "val", "test"])
    # ------------------------------------------------------------------
    # Leakage and integrity checks
    # ------------------------------------------------------------------
    split_groups = {
        "train": set(train_df["leaf_group"]),
        "val": set(val_df["leaf_group"]),
        "test": set(test_df["leaf_group"]),
    }
    overlaps = {
        "train_val": len(split_groups["train"] & split_groups["val"]),
        "train_test": len(split_groups["train"] & split_groups["test"]),
        "val_test": len(split_groups["val"] & split_groups["test"]),
    }
    all_rows = pd.concat([train_df, val_df, test_df], ignore_index=True)
    duplicate_paths = int(all_rows["relative_path"].duplicated().sum())
    leaf_pure = all(
        len(set(all_rows.loc[all_rows["leaf_group"] == g, "split"])) == 1
        for g in all_rows["leaf_group"].unique()
    )
    assert all(v == 0 for v in overlaps.values()), f"Leaf-group leakage detected: {overlaps}"
    assert duplicate_paths == 0, "Duplicate image paths found."
    assert leaf_pure, "A leaf group appears in multiple splits."
    print(f"Leakage check passed. Overlaps: {overlaps}. Duplicate paths: {duplicate_paths}.")

    print("Auditing image files (dimensions, mode, readability) ...")
    audit = audit_images(all_rows["relative_path"].tolist())
    print(f"Sizes: {dict(audit['sizes'])} | Modes: {dict(audit['modes'])} | Unreadable: {len(audit['unreadable'])}")

    # ------------------------------------------------------------------
    # Dataset information document
    # ------------------------------------------------------------------
    n_train, n_val, n_test = len(train_df), len(val_df), len(test_df)
    total = n_train + n_val + n_test
    n_groups_split = {k: len(v) for k, v in split_groups.items()}
    healthy_classes = [c for c in CLASS_NAMES if is_healthy(c)]
    raw_crops = sorted({c.split("___")[0] for c in CLASS_NAMES})
    crop_names = sorted({crop_name(c + "___healthy") for c in raw_crops})

    lines = []
    lines.append("=" * 78)
    lines.append("PlantVillage Dataset - Project Data Sheet")
    lines.append("CSC-342(L) Artificial Neural Networks and Deep Learning - Final Project")
    lines.append("Project CNN-01: Plant Leaf Disease Classification")
    lines.append("Student: Haroon Ajmal Khan Afridi | Registration No. 15181")
    lines.append("=" * 78)
    lines.append("")
    lines.append("1. SOURCE AND CITATION")
    lines.append("-" * 78)
    lines.append("Dataset name : PlantVillage (raw / color configuration)")
    lines.append("GitHub URL   : https://github.com/spMohanty/PlantVillage-Dataset")
    lines.append("HF mirror    : https://huggingface.co/datasets/mohanty/PlantVillage")
    lines.append("Paper        : Mohanty, S. P., Hughes, D. P., & Salathe, M. (2016). Using Deep")
    lines.append("               Learning for Image-Based Plant Disease Detection. Frontiers in")
    lines.append("               Plant Science, 7, 1419. https://doi.org/10.3389/fpls.2016.01419")
    lines.append("License      : CC BY-SA 3.0 (as declared on the official Hugging Face mirror).")
    lines.append("Leaf grouping: leaf_grouping/leaf-map.json from the official repository.")
    lines.append("Download     : python scripts/download_dataset.py")
    lines.append("")
    lines.append("2. CONTENT AND STRUCTURE")
    lines.append("-" * 78)
    lines.append(f"Images used          : {total:,} colour leaf images (converted to RGB on load)")
    lines.append(f"Classes              : {len(CLASS_NAMES)} ({len(healthy_classes)} healthy + {len(CLASS_NAMES) - len(healthy_classes)} disease)")
    lines.append(f"Crop species         : {len(raw_crops)} ({', '.join(crop_names)})")
    lines.append(f"Image dimensions     : {dict(audit['sizes'])} (all files inspected with Pillow)")
    lines.append(f"Colour modes         : {dict(audit['modes'])}")
    lines.append(f"Unreadable images    : {len(audit['unreadable'])}")
    lines.append("File layout          : raw/color/<Class_Name>/<uuid>___<leaf_id>.JPG")
    lines.append("Label structure      : <Crop>___<Condition>, e.g. Tomato___Early_blight")
    lines.append("Input to the model   : 128 x 128 x 3 RGB image (resized during loading)")
    lines.append("Target variable      : integer class label in [0, 37] (38-way classification)")
    lines.append("")
    lines.append("3. SPLIT PROTOCOL (LEAKAGE-FREE, GROUPED AND STRATIFIED)")
    lines.append("-" * 78)
    lines.append("Ratio                : 70% train / 15% validation / 15% test")
    lines.append("Grouping unit        : physical leaf (official Class:::leaf group where available;")
    lines.append("                       otherwise <class>:::unmapped::<source leaf id>)")
    lines.append(f"Random seed          : {SEED}")
    lines.append("Assignment rule      : within each class, leaf groups are shuffled and greedily")
    lines.append("                       assigned (largest first) to the split with the greatest")
    lines.append("                       unmet image-count target, keeping class ratios near 70/15/15.")
    lines.append("Leakage checks       : train/val overlap = 0, train/test overlap = 0, val/test overlap = 0")
    lines.append("Duplicate image paths: 0")
    lines.append(f"Training set         : {n_train:,} images | {n_groups_split['train']:,} leaf groups")
    lines.append(f"Validation set       : {n_val:,} images | {n_groups_split['val']:,} leaf groups")
    lines.append(f"Test set             : {n_test:,} images | {n_groups_split['test']:,} leaf groups")
    lines.append(f"Actual ratios        : {n_train / total:.2%} / {n_val / total:.2%} / {n_test / total:.2%}")
    lines.append("")
    lines.append("4. PREPROCESSING SUMMARY")
    lines.append("-" * 78)
    lines.append("* Every image is decoded as 3-channel RGB and resized to 128 x 128 (bilinear in tf.data).")
    lines.append("* Pixel values are rescaled from [0, 255] to [0, 1] by a Rescaling layer built into")
    lines.append("  the model, so training and deployment use identical preprocessing.")
    lines.append("* Config B adds on-the-fly augmentation during training only: random horizontal and")
    lines.append("  vertical flip, rotation +/- 28.8 degrees, translation +/- 8%, zoom +/- 10% and")
    lines.append("  contrast +/- 15%. Validation/test images are never augmented.")
    lines.append("")
    lines.append("5. PER-CLASS SUMMARY")
    lines.append("-" * 78)
    header = f"{'#':>2}  {'Class (PlantVillage folder name)':<58} {'Train':>6} {'Val':>5} {'Test':>5} {'Total':>6} {'Groups':>7}"
    lines.append(header)
    lines.append("-" * len(header))
    for _, row in summary.iterrows():
        lines.append(
            f"{int(row['label']):>2}  {row['class_name']:<58} {int(row['train_images']):>6} "
            f"{int(row['val_images']):>5} {int(row['test_images']):>5} {int(row['total_images']):>6} {int(row['total_leaf_groups']):>7}"
        )
    lines.append("")
    lines.append("6. NOTES AND LIMITATIONS")
    lines.append("-" * 78)
    lines.append("* The repository README mentions 54,306 images; the official colour split files")
    lines.append(f"  enumerate {total:,} images, which is the exact number used in this project.")
    lines.append("* PlantVillage images are photographed mostly on uniform backgrounds. Performance on")
    lines.append("  real field photos (cluttered backgrounds, shadows, multiple leaves) can be lower.")
    lines.append("* Leaf groups come from the official leaf-map where available. Legacy files absent")
    lines.append("  from the map are conservatively grouped by their source leaf identifier.")
    lines.append("* Class counts are imbalanced (e.g. Potato healthy is small while Tomato classes")
    lines.append("  are large), therefore macro-averaged precision, recall and F1 are reported next")
    lines.append("  to accuracy and weighted F1.")
    lines.append("")
    (DATASET_DIR / "dataset_information.txt").write_text("\n".join(lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    print("Plotting class distribution ...")
    plot_class_distribution(summary, RESULTS_DIR / "class_distribution.png")

    # 12 representative samples spread over crops and conditions.
    sample_classes = [
        "Apple___Apple_scab",
        "Apple___healthy",
        "Cherry_(including_sour)___Powdery_mildew",
        "Corn_(maize)___Common_rust_",
        "Grape___Black_rot",
        "Orange___Haunglongbing_(Citrus_greening)",
        "Peach___healthy",
        "Potato___Early_blight",
        "Potato___healthy",
        "Strawberry___Leaf_scorch",
        "Tomato___Early_blight",
        "Tomato___healthy",
    ]
    rng = random.Random(SEED)
    selected = []
    for cls in sample_classes:
        rows = test_df[test_df["class_name"] == cls]
        row = rows.iloc[rng.randrange(len(rows))]
        selected.append({"class_name": cls, "relative_path": row["relative_path"]})
    plot_dataset_samples(selected, RESULTS_DIR / "dataset_samples.png")

    print("Dataset preparation complete.")
    print(f"Train {n_train:,} | Val {n_val:,} | Test {n_test:,} | Leaf groups {sum(n_groups_split.values()):,}")


if __name__ == "__main__":
    main()
