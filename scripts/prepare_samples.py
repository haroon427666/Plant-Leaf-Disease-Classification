"""Select one confidently-correct test image per class as a Streamlit demo sample.

Requires ``results/test_predictions_improved.csv`` produced by ``python -m src.evaluate``.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CLASS_NAMES,
    DATASET_DIR,
    RESULTS_DIR,
    SAMPLE_IMAGES_DIR,
    condition_name,
    crop_name,
    is_healthy,
    pretty_class_name,
)


def main() -> None:
    pred_path = RESULTS_DIR / "test_predictions_improved.csv"
    if not pred_path.exists():
        raise FileNotFoundError("Run evaluation first (python -m src.evaluate).")
    df = pd.read_csv(pred_path)
    correct = df[df["correct"] == 1].sort_values("confidence", ascending=False)

    SAMPLE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    for old in SAMPLE_IMAGES_DIR.glob("sample_*.jpg"):
        old.unlink()

    manifest = []
    for idx, class_name in enumerate(CLASS_NAMES, start=1):
        candidates = correct[correct["true_class"] == class_name]
        if candidates.empty:
            print(f"WARNING: no correct test prediction for {class_name}; skipping.")
            continue
        row = candidates.iloc[0]
        src = DATASET_DIR / row["relative_path"]
        dst = SAMPLE_IMAGES_DIR / f"sample_{idx:02d}.jpg"
        with Image.open(src) as img:
            img.convert("RGB").save(dst, "JPEG", quality=92)
        manifest.append(
            {
                "file": dst.name,
                "class_name": class_name,
                "pretty_name": pretty_class_name(class_name),
                "crop": crop_name(class_name),
                "condition": condition_name(class_name),
                "healthy": bool(is_healthy(class_name)),
                "test_confidence": round(float(row["confidence"]), 4),
                "source_test_image": row["relative_path"],
            }
        )

    (SAMPLE_IMAGES_DIR / "samples.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {len(manifest)} sample leaf images to {SAMPLE_IMAGES_DIR}")


if __name__ == "__main__":
    main()
