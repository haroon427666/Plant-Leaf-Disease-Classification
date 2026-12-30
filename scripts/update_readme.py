"""Fill README.md and docs/viva_prep.md with real numbers and deployment links.

Usage (after training + evaluation):
    python scripts/update_readme.py

Reads results/metrics.json, models/deploy_metadata.json and docs/deployment.json.
Safe to run repeatedly.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DOCS_DIR, MODELS_DIR, RESULTS_DIR, ROOT_DIR, DATASET_DIR  # noqa: E402


def pct(x: float, d: int = 2) -> str:
    return f"{x * 100:.{d}f}%"


def load_links() -> dict:
    links = {"github_url": "", "streamlit_url": ""}
    dep = DOCS_DIR / "deployment.json"
    if dep.exists():
        try:
            links.update(json.loads(dep.read_text(encoding="utf-8")))
        except Exception:
            pass
    if os.environ.get("GITHUB_REPO_URL", "").strip():
        links["github_url"] = os.environ["GITHUB_REPO_URL"].strip()
    if os.environ.get("LIVE_APP_URL", "").strip():
        links["streamlit_url"] = os.environ["LIVE_APP_URL"].strip()
    return links


def main() -> None:
    metrics_path = RESULTS_DIR / "metrics.json"
    if not metrics_path.exists():
        raise SystemExit("results/metrics.json not found — run `python -m src.evaluate` first.")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    imp = metrics["configs"]["improved"]
    base = metrics["configs"].get("baseline", {})
    links = load_links()

    # ------------------------------------------------------------------ README
    readme_path = ROOT_DIR / "README.md"
    if readme_path.exists():
        text = readme_path.read_text(encoding="utf-8")

        def link_row(label: str, url: str, fallback: str) -> str:
            if url:
                return f"| {label} | [{'Live Streamlit application' if 'Streamlit' in label else 'GitHub repository'}]({url}) |"
            return f"| {label} | {fallback} |"

        if links.get("streamlit_url"):
            text = re.sub(r"\| 🚀 \*\*Live Streamlit application\*\* \|.*", lambda m: link_row("🚀 **Live Streamlit application**", links["streamlit_url"], ""), text)
        if links.get("github_url"):
            text = re.sub(r"\| 💻 \*\*GitHub repository\*\* \|.*", lambda m: link_row("💻 **GitHub repository**", links["github_url"], ""), text)

        lines = ["<!-- RESULTS_START -->"]
        lines.append("| Metric | Config A — Baseline CNN | Config B — Improved CNN (deployed) |")
        lines.append("|---|---:|---:|")
        if base:
            lines.append(f"| Test accuracy | {pct(base['accuracy'])} | **{pct(imp['accuracy'])}** |")
            lines.append(f"| Top-3 accuracy | {pct(base['top3_accuracy'])} | **{pct(imp['top3_accuracy'])}** |")
            lines.append(f"| Macro precision | {pct(base['precision_macro'])} | **{pct(imp['precision_macro'])}** |")
            lines.append(f"| Macro recall | {pct(base['recall_macro'])} | **{pct(imp['recall_macro'])}** |")
            lines.append(f"| Macro F1-score | {pct(base['f1_macro'])} | **{pct(imp['f1_macro'])}** |")
            lines.append(f"| Weighted F1-score | {pct(base['f1_weighted'])} | **{pct(imp['f1_weighted'])}** |")
            lines.append(f"| Test loss | {base['test_loss']:.4f} | **{imp['test_loss']:.4f}** |")
            lines.append(f"| Total parameters | {base['total_params']:,} | **{imp['total_params']:,}** |")
            lines.append(f"| Model size | {base['model_size_mb']:.2f} MB | **{imp['model_size_mb']:.2f} MB** |")
            lines.append(f"| Training time | {base['training_time_min']:.2f} min | {imp['training_time_min']:.2f} min |")
            lines.append(f"| Epochs run | {base['epochs_run']} | {imp['epochs_run']} (best epoch {imp['best_epoch']}) |")
        else:
            lines.append(f"| Test accuracy | _not evaluated_ | **{pct(imp['accuracy'])}** |")
            lines.append(f"| Macro F1-score | _not evaluated_ | **{pct(imp['f1_macro'])}** |")
            lines.append(f"| Top-3 accuracy | _not evaluated_ | **{pct(imp['top3_accuracy'])}** |")
            lines.append(f"| Test images | {imp['test_images']:,} | {imp['test_images']:,} |")
        lines.append("<!-- RESULTS_END -->")
        block = "\n".join(lines)
        text = re.sub(r"<!-- RESULTS_START -->.*?<!-- RESULTS_END -->", lambda m: block, text, flags=re.S)

        # Replace training-environment paragraph with measured runtime facts
        if base:
            device_label = "GPU" if "GPU" in str(imp.get("training_device", "")) else "CPU"
            measured = (
                f"**Measured training time (this run):** Config A baseline trained for {base.get('epochs_run', '—')} epochs in "
                f"{base.get('training_time_min', 0):.2f} min; Config B improved trained for {imp.get('epochs_run', '—')} epochs in "
                f"{imp.get('training_time_min', 0):.2f} min ({imp.get('epoch_time_mean_sec', 0):.1f} s/epoch). "
                f"Both ran on {device_label} hardware; runtime details are in `models/*_metadata.json`. "
                f"Exact times are recorded in `results/metrics.json`.\n"
            )
            text = re.sub(
                r"(?:Expected training time with the RTX A1000 GPU:|\*\*Measured training time \(this run\):\*\*).*?\n",
                lambda m: measured,
                text,
            )
        readme_path.write_text(text, encoding="utf-8")
        print("Updated", readme_path)

    # ------------------------------------------------------------------ viva prep
    viva_path = DOCS_DIR / "viva_prep.md"
    if viva_path.exists():
        text = viva_path.read_text(encoding="utf-8")
        mapping = {
            "IMP_ACC": pct(imp["accuracy"]),
            "IMP_F1": pct(imp["f1_macro"]),
            "IMP_TOP3": pct(imp["top3_accuracy"]),
            "IMP_PREC": pct(imp["precision_macro"]),
            "IMP_REC": pct(imp["recall_macro"]),
            "IMP_WF1": pct(imp["f1_weighted"]),
            "IMP_LOSS": f"{imp['test_loss']:.4f}",
            "IMP_PARAMS": f"{imp['total_params']:,}",
            "IMP_SIZE": f"{imp['model_size_mb']:.2f} MB",
            "IMP_TIME": f"{imp['training_time_min']:.2f} min",
            "IMP_EPOCHS_RUN": str(imp["epochs_run"]),
            "IMP_BEST_EPOCH": str(imp["best_epoch"]),
        }
        if base:
            param_red = (1 - imp["total_params"] / base["total_params"]) * 100
            mapping.update({
                "BASE_ACC": pct(base["accuracy"]),
                "BASE_F1": pct(base["f1_macro"]),
                "BASE_TOP3": pct(base["top3_accuracy"]),
                "BASE_PREC": pct(base["precision_macro"]),
                "BASE_REC": pct(base["recall_macro"]),
                "BASE_WF1": pct(base["f1_weighted"]),
                "BASE_LOSS": f"{base['test_loss']:.4f}",
                "BASE_PARAMS": f"{base['total_params']:,}",
                "BASE_SIZE": f"{base['model_size_mb']:.2f} MB",
                "BASE_TIME": f"{base['training_time_min']:.2f} min",
                "BASE_EPOCHS_RUN": str(base["epochs_run"]),
                "PARAM_RED": f"{param_red:.1f}%",
                "ACC_DELTA": f"{(imp['accuracy'] - base['accuracy']) * 100:+.2f}",
                "F1_DELTA": f"{(imp['f1_macro'] - base['f1_macro']) * 100:+.2f}",
            })
            # update best classes note with actual data if available
            pcf = RESULTS_DIR / "per_class_metrics_improved.csv"
        for key, val in mapping.items():
            text = text.replace("{{" + key + "}}", val)
        if links.get("github_url"):
            text += f"\n\n---\n\n**GitHub repository:** {links['github_url']}\n"
        if links.get("streamlit_url"):
            text += f"\n**Live Streamlit app:** {links['streamlit_url']}\n"
        viva_path.write_text(text, encoding="utf-8")
        print("Updated", viva_path)


if __name__ == "__main__":
    main()
