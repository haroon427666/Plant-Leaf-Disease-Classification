"""Prepare the PlantVillage colour images and metadata inside ``dataset/``.

The raw ``raw/color`` folder (811 MB, 54,305 images) is intentionally excluded
from Git.  This helper reconstructs the expected layout either from an existing
clone of the official repository or by cloning it from GitHub::

    dataset/
      raw/color/<Class_Name>/*.JPG
      metadata/leaf-map.json
      metadata/PlantVillage_README.md
      metadata/CITATION.cff

Usage:
    python scripts/download_dataset.py                      # clone from GitHub
    python scripts/download_dataset.py --source "D:/path/PlantVillage-Dataset-master"

Afterwards run ``python scripts/prepare_data.py`` to build the 70/15/15 splits.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
RAW_COLOR_DIR = DATASET_DIR / "raw" / "color"
METADATA_DIR = DATASET_DIR / "metadata"
REPO_URL = "https://github.com/spMohanty/PlantVillage-Dataset.git"

# PlantVillage sub-folders that are not needed for this project.
IGNORE_COPY = shutil.ignore_patterns("*.py", "__pycache__", "*.md")


def copy_from_source(source: Path) -> int:
    src_color = source / "raw" / "color"
    if not src_color.exists():
        raise FileNotFoundError(f"raw/color not found under {source}")
    if RAW_COLOR_DIR.exists():
        shutil.rmtree(RAW_COLOR_DIR)
    RAW_COLOR_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"Copying {src_color} -> {RAW_COLOR_DIR} (811 MB) ...")
    shutil.copytree(src_color, RAW_COLOR_DIR, ignore=IGNORE_COPY)

    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    mappings = [
        (source / "leaf_grouping" / "leaf-map.json", METADATA_DIR / "leaf-map.json"),
        (source / "README.md", METADATA_DIR / "PlantVillage_README.md"),
        (source / "CITATION.cff", METADATA_DIR / "CITATION.cff"),
    ]
    for src, dst in mappings:
        if src.exists():
            shutil.copy2(src, dst)
            print(f"Copied metadata: {src.name}")
        else:
            print(f"WARNING: optional metadata file not found: {src}")

    count = sum(1 for p in RAW_COLOR_DIR.rglob("*") if p.is_file())
    print(f"Colour images available: {count:,}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Download / stage PlantVillage colour images.")
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Existing local clone of PlantVillage-Dataset (skips git clone).",
    )
    args = parser.parse_args()

    if args.source is not None:
        copy_from_source(args.source.expanduser().resolve())
        return

    local_default = DATASET_DIR / "PlantVillage-Dataset-master"
    if local_default.exists():
        print(f"Found existing local clone at {local_default}; staging from it.")
        copy_from_source(local_default)
        return

    with tempfile.TemporaryDirectory(prefix="plantvillage_") as tmp:
        target = Path(tmp) / "PlantVillage-Dataset"
        print(f"Cloning {REPO_URL} (depth 1) into a temporary folder ...")
        subprocess.run(
            ["git", "clone", "--depth", "1", REPO_URL, str(target)],
            check=True,
        )
        copy_from_source(target)

    print("\nDataset ready. Next step: python scripts/prepare_data.py")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover - CLI convenience
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
