"""Dataset manifest creation, grouped splitting and tf.data input pipelines."""

from __future__ import annotations

import csv
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    DATASET_DIR,
    IMG_SIZE,
    SEED,
    SPLITS_DIR,
    TEST_SPLIT,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
)

LEAF_COPY_RE = re.compile(r"\s+copy(?:\s+\d+)?$", flags=re.IGNORECASE)


def normalize_leaf_id(path_or_name: str) -> str:
    """Extract the original leaf identifier from a PlantVillage filename.

    Example: ``.../Tomato___healthy/<uuid>___GH_HL Leaf 466.1.JPG`` -> ``gh_hl leaf 466.1``.
    Leaf-map keys are lowercase, so the identifier is normalized to lowercase.
    """
    name = os.path.basename(str(path_or_name))
    suffix = name.split("___")[-1].rsplit(".", 1)[0]
    return suffix.strip().lower()


def _leaf_group_for(class_name: str, image_path: str, leaf_map: dict) -> str:
    """Map an image to its physical-leaf group using the official leaf map."""
    leaf_id = normalize_leaf_id(image_path)
    values = leaf_map.get(leaf_id)
    if values:
        matching = [v.split(":::", 1)[1] for v in values if v.startswith(f"{class_name}:::")]
        if matching:
            # Verified during data audit: there is never more than one match per
            # (class, leaf_id) pair.
            return f"{class_name}:::{matching[0]}"

    # Fallback: leaf-map does not cover every legacy file. Group by the source
    # leaf identifier itself (ignoring duplicated "copy N" files).
    stem = LEAF_COPY_RE.sub("", leaf_id)
    return f"{class_name}:::unmapped::{stem}"


def build_leaf_groups(image_paths: list[str], leaf_map: dict) -> dict[str, dict[str, list[str]]]:
    """Return ``{class_name: {group_key: [relative_image_paths]}}``."""
    groups: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for rel_path in image_paths:
        parts = Path(rel_path).parts
        # Expected: raw/color/<class_name>/<file>.JPG
        class_name = parts[-2]
        if class_name not in CLASS_TO_INDEX:
            raise ValueError(f"Unexpected class directory: {class_name}")
        group_key = _leaf_group_for(class_name, rel_path, leaf_map)
        # Store paths relative to the dataset directory (raw/color/...) using '/'.
        normalized = Path(rel_path).as_posix().lstrip("/")
        idx = normalized.find("raw/color/")
        if idx > 0:
            normalized = normalized[idx:]
        groups[class_name][group_key].append(normalized)
    return groups


def assign_groups_to_splits(
    groups: dict[str, dict[str, list[str]]],
    seed: int = SEED,
    ratios: tuple[float, float, float] = (TRAIN_SPLIT, VALIDATION_SPLIT, TEST_SPLIT),
) -> dict[str, list[dict]]:
    """Grouped, class-stratified 70/15/15 split.

    Every leaf group is assigned *as a unit* to exactly one split, so no image of
    a physical leaf can appear in more than one split. Within each class, the
    largest groups are placed first into whichever split has the greatest unmet
    image target; this keeps the per-class image ratios close to 70/15/15.
    """
    rng = random.Random(seed)
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    split_names = ["train", "val", "test"]

    for class_name in CLASS_NAMES:
        class_groups = groups.get(class_name, {})
        if not class_groups:
            raise ValueError(f"No images found for class {class_name}")
        label = CLASS_TO_INDEX[class_name]

        items = list(class_groups.items())
        rng.shuffle(items)
        # Stable sort: largest groups first, ties keep the shuffled order.
        items.sort(key=lambda kv: -len(kv[1]))

        total = sum(len(paths) for _, paths in items)
        targets = [total * r for r in ratios]
        counts = [0.0, 0.0, 0.0]

        for group_key, paths in items:
            deficits = [(targets[i] - counts[i]) / targets[i] for i in range(3)]
            chosen = max(range(3), key=lambda i: deficits[i])
            split_name = split_names[chosen]
            for rel_path in sorted(paths):
                splits[split_name].append(
                    {
                        "split": split_name,
                        "relative_path": rel_path,
                        "class_name": class_name,
                        "label": label,
                        "leaf_group": group_key,
                    }
                )
            counts[chosen] += len(paths)

    for split_name in split_names:
        splits[split_name].sort(key=lambda r: (r["label"], r["relative_path"]))
    return splits


def write_split_manifests(
    splits: dict[str, list[dict]],
    out_dir: Path = SPLITS_DIR,
    dataset_dir: Path = DATASET_DIR,
) -> pd.DataFrame:
    """Write train/val/test CSV manifests plus a per-class summary table."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = ["split", "relative_path", "class_name", "label", "leaf_group"]

    for split_name, rows in splits.items():
        with open(out_dir / f"{split_name}.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    frames = []
    for split_name, rows in splits.items():
        df = pd.DataFrame(rows)
        df["exists"] = [ (Path(dataset_dir) / p).exists() for p in df["relative_path"] ]
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)

    summary_rows = []
    for class_name in CLASS_NAMES:
        cls_df = all_df[all_df["class_name"] == class_name]
        row = {"class_name": class_name, "label": CLASS_TO_INDEX[class_name]}
        for split_name in ["train", "val", "test"]:
            sub = cls_df[cls_df["split"] == split_name]
            row[f"{split_name}_images"] = int(len(sub))
            row[f"{split_name}_leaf_groups"] = int(sub["leaf_group"].nunique())
        row["total_images"] = int(len(cls_df))
        row["total_leaf_groups"] = int(cls_df["leaf_group"].nunique())
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "split_summary.csv", index=False)
    return summary


def load_split_df(split: str, splits_dir: Path = SPLITS_DIR) -> pd.DataFrame:
    path = Path(splits_dir) / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Split manifest not found: {path}. Run scripts/prepare_data.py first."
        )
    return pd.read_csv(path)


# ----------------------------------------------------------------------------
# TensorFlow input pipeline (imported lazily to keep manifest utilities light)
# ----------------------------------------------------------------------------
def _decode_image(path, label, img_size):
    import tensorflow as tf

    image = tf.io.read_file(path)
    # decode_image auto-detects JPEG/PNG and always returns 3 RGB channels.
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.convert_image_dtype(image, tf.float32)  # -> [0, 1]
    image = tf.image.resize(image, img_size, method="bilinear")
    # Keep values in [0, 255]; the model's first layer performs Rescaling(1/255).
    image = image * 255.0
    return image, label


def make_dataset(
    split: str,
    training: bool = False,
    batch_size: int = BATCH_SIZE,
    img_size: tuple[int, int] = IMG_SIZE,
    seed: int = SEED,
    dataset_dir: Path = DATASET_DIR,
    splits_dir: Path = SPLITS_DIR,
    shuffle_buffer: int | None = None,
):
    """Create a batched ``tf.data.Dataset`` of ``(image_float_in_0_255, label)``.

    For training, the full dataset is shuffled (``buffer_size=len(paths)``) so that
    every epoch is an independent random permutation. A smaller buffer would leave
    the CSV's class-sorted tail unshuffled at the end of each epoch, biasing the
    final gradient steps toward the last classes.
    """
    import tensorflow as tf

    df = load_split_df(split, splits_dir=splits_dir)
    paths = [str(Path(dataset_dir) / p) for p in df["relative_path"].tolist()]
    labels = df["label"].astype(np.int32).to_numpy()

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        buffer_size = len(paths) if shuffle_buffer is None else min(int(shuffle_buffer), len(paths))
        ds = ds.shuffle(buffer_size=buffer_size, seed=seed, reshuffle_each_iteration=True)

    def _map(path, label):
        return _decode_image(path, label, img_size)

    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def load_image_array(image, img_size: tuple[int, int] = IMG_SIZE) -> np.ndarray:
    """Convert a PIL image or path into a ``(1, H, W, 3)`` float32 array in [0, 255].

    The model contains its own ``Rescaling(1/255)`` layer, therefore raw pixel
    values are passed here exactly like during training.
    """
    from PIL import Image, ImageOps

    if isinstance(image, (str, os.PathLike)):
        image = Image.open(image)
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize(img_size, Image.Resampling.LANCZOS)
    arr = np.asarray(image, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def count_images_on_disk(color_dir: Path) -> dict:
    """Quick audit of the extracted color dataset."""
    color_dir = Path(color_dir)
    counts = {}
    for class_name in CLASS_NAMES:
        cdir = color_dir / class_name
        counts[class_name] = sum(
            1
            for p in cdir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ) if cdir.exists() else 0
    return counts
