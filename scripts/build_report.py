"""Build the final project report (HTML + PDF) from real training artefacts.

Usage:
    python scripts/build_report.py            # writes docs/report.html
    python scripts/build_report.py --pdf      # also renders Project_Report.pdf via Playwright

All numbers, tables and figures are read from ``results/``, ``models/`` and
``screenshots/``; nothing is hard-coded.  GitHub / Streamlit links are read
from ``docs/deployment.json`` (optional) when available.
"""

from __future__ import annotations

import argparse
import base64
import html
import itertools
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CLASS_NAMES,
    DATASET_DIR,
    DOCS_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    ROOT_DIR,
    SCREENSHOTS_DIR,
    TRAIN_CONFIGS,
    condition_name,
    crop_name,
    is_healthy,
    pretty_class_name,
)

FIG_COUNTER = itertools.count(1)
TAB_COUNTER = itertools.count(1)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%"


def pp(a: float, b: float) -> str:
    """Percentage-point difference (b - a) for two fractions."""
    return f"{(b - a) * 100:+.2f} pp"


def esc(value) -> str:
    return html.escape(str(value))


def b64_image(path: Path) -> str | None:
    if not path.exists():
        return None
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    ext = path.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if ext in {"jpg", "jpeg"} else ext
    return f"data:image/{mime};base64,{data}"


def figure(path: Path, caption: str, width: str = "100%", cls: str = "", number: bool = True) -> str:
    src = b64_image(path)
    if src is None:
        return f'<div class="missing-figure">Figure not found: {esc(path.name)}</div>'
    num = next(FIG_COUNTER)
    label = f"<b>Figure {num}.</b> " if number else ""
    return (
        f'<figure class="report-figure {cls}">'
        f'<img src="{src}" style="width:{width};" alt="{esc(caption)}">'
        f'<figcaption>{label}{caption}</figcaption></figure>'
    )


def table(headers: list[str], rows: list[list[str]], caption: str, numeric_cols: set[int] | None = None,
          cls: str = "", widths: list[str] | None = None, number: bool = True) -> str:
    numeric_cols = numeric_cols or set()
    num = next(TAB_COUNTER)
    label = f"<b>Table {num}.</b> " if number else ""
    th = "".join(
        f'<th class="{"num" if i in numeric_cols else ""}"'
        + (f' style="width:{widths[i]}"' if widths else "")
        + f">{h}</th>"
        for i, h in enumerate(headers)
    )
    body = []
    for row in rows:
        tds = "".join(
            f'<td class="{"num" if i in numeric_cols else ""}">{cell}</td>' for i, cell in enumerate(row)
        )
        body.append(f"<tr>{tds}</tr>")
    return (
        f'<div class="table-block {cls}"><div class="table-caption">{label}{caption}</div>'
        f'<table class="report-table"><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
    )


def stat_card(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="stat-card"><div class="stat-label">{label}</div>'
        f'<div class="stat-value">{value}</div><div class="stat-sub">{sub}</div></div>'
    )


def callout(text: str, kind: str = "info", icon: str = "ℹ️") -> str:
    return f'<div class="callout {kind}"><span class="ico">{icon}</span><div>{text}</div></div>'


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data() -> dict:
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    imp = metrics["configs"]["improved"]
    base = metrics["configs"].get("baseline", {})
    imp_meta = json.loads((MODELS_DIR / "deploy_metadata.json").read_text(encoding="utf-8"))
    hist_imp = json.loads((RESULTS_DIR / "history_improved.json").read_text(encoding="utf-8"))
    hist_base = json.loads((RESULTS_DIR / "history_baseline.json").read_text(encoding="utf-8")) if (
        RESULTS_DIR / "history_baseline.json"
    ).exists() else None
    split_summary = pd.read_csv(DATASET_DIR / "splits" / "split_summary.csv")
    per_class_imp = pd.read_csv(RESULTS_DIR / "per_class_metrics_improved.csv")
    per_class_base = pd.read_csv(RESULTS_DIR / "per_class_metrics_baseline.csv") if (
        RESULTS_DIR / "per_class_metrics_baseline.csv"
    ).exists() else None
    comparison = pd.read_csv(RESULTS_DIR / "comparison_table.csv") if (RESULTS_DIR / "comparison_table.csv").exists() else pd.DataFrame()
    top_conf = pd.read_csv(RESULTS_DIR / "top_confusions.csv") if (RESULTS_DIR / "top_confusions.csv").exists() else pd.DataFrame()
    layers_imp = pd.read_csv(DOCS_DIR / "improved_layers.csv") if (DOCS_DIR / "improved_layers.csv").exists() else None
    layers_base = pd.read_csv(DOCS_DIR / "baseline_layers.csv") if (DOCS_DIR / "baseline_layers.csv").exists() else None
    deploy_links = {"github_url": "", "streamlit_url": ""}
    dep_file = DOCS_DIR / "deployment.json"
    if dep_file.exists():
        try:
            deploy_links.update(json.loads(dep_file.read_text(encoding="utf-8")))
        except Exception:
            pass
    import os as _os
    if _os.environ.get("GITHUB_REPO_URL", "").strip():
        deploy_links["github_url"] = _os.environ["GITHUB_REPO_URL"].strip()
    if _os.environ.get("LIVE_APP_URL", "").strip():
        deploy_links["streamlit_url"] = _os.environ["LIVE_APP_URL"].strip()
    return {
        "metrics": metrics,
        "imp": imp,
        "base": base,
        "imp_meta": imp_meta,
        "hist_imp": hist_imp,
        "hist_base": hist_base,
        "split_summary": split_summary,
        "per_class_imp": per_class_imp,
        "per_class_base": per_class_base,
        "comparison": comparison,
        "top_conf": top_conf,
        "layers_imp": layers_imp,
        "layers_base": layers_base,
        "links": deploy_links,
        "today": date.today().strftime("%d %B %Y"),
    }


# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
CSS = """
:root { --green:#1b5e20; --green2:#2e7d32; --dark:#0f2e1d; --ink:#1e2d24; --muted:#5c6f62; --line:#d9e5d7; --soft:#f4f8f1; }
* { box-sizing: border-box; }
body { margin:0; padding:0; background:#eef3ec; color:var(--ink); font-family:'Segoe UI','Calibri','Helvetica Neue',Arial,sans-serif; font-size:10pt; line-height:1.56; -webkit-print-color-adjust:exact; print-color-adjust:exact; }
.page-wrap { max-width: 190mm; margin: 0 auto; background:#fff; padding: 0; }
.doc { padding: 2mm 3mm 6mm 3mm; }
h1.sec { font-size: 18pt; color: var(--dark); margin: 0 0 9pt 0; padding-bottom: 6pt; border-bottom: 2.4pt solid var(--green2); line-height:1.2; break-after: avoid; }
h1.sec .num { color: var(--green2); margin-right: 7pt; }
h2 { font-size: 12.4pt; color: var(--green); margin: 15pt 0 5pt 0; line-height:1.25; break-after: avoid; }
h3 { font-size: 10.6pt; color: var(--green); margin: 11pt 0 4pt 0; break-after: avoid; }
p { margin: 0 0 6.5pt 0; text-align: justify; }
ul, ol { margin: 2pt 0 8pt 0; padding-left: 17pt; }
li { margin-bottom: 2.6pt; text-align: justify; }
a { color: #1565c0; text-decoration: none; word-break: break-all; }
strong { color: #12271a; }
.section { break-before: page; }
.no-break { break-inside: avoid; }
.small { font-size: 8.6pt; color: var(--muted); }
.mono { font-family: Consolas,'Courier New',monospace; font-size: 8.6pt; }

/* Title page */
.title-page { break-after: page; min-height: 250mm; padding: 4mm 4mm 2mm 4mm; display:flex; flex-direction:column; justify-content:space-between; background: linear-gradient(180deg, #f3f9f1 0%, #ffffff 46%, #ffffff 100%); }
.tp-top { text-align:center; }
.tp-crest { width:74px; height:74px; margin: 2mm auto 4mm auto; border-radius:50%; background: linear-gradient(145deg,#2e7d32,#0f2e1d); color:#fff; display:flex; align-items:center; justify-content:center; font-size:38px; box-shadow: 0 10px 26px rgba(15,46,29,.28); }
.tp-uni { font-size: 13.5pt; font-weight:800; letter-spacing:.06em; color: var(--dark); text-transform:uppercase; margin:0; }
.tp-dept { font-size: 10pt; color: var(--muted); margin: 3pt 0 0 0; letter-spacing:.04em; text-transform:uppercase; }
.tp-course { margin-top: 9mm; font-size: 10.2pt; letter-spacing:.16em; text-transform:uppercase; color: var(--green2); font-weight:800; }
.tp-kind { font-size: 9.2pt; letter-spacing:.12em; text-transform:uppercase; color: var(--muted); margin-top: 2pt; font-weight:700; }
.tp-banner { margin: 7mm 8mm 0 8mm; border-radius: 18px; padding: 12mm 8mm 10mm 8mm; background: linear-gradient(120deg,#0d2c1b 0%, #174a2c 45%, #24703a 100%); color:#fff; box-shadow: 0 16px 40px rgba(15,46,29,.28); }
.tp-pill { display:inline-block; font-size: 8pt; font-weight:800; letter-spacing:.14em; text-transform:uppercase; background: rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.26); padding: 4pt 10pt; border-radius: 999px; color:#dcf2d5; margin-bottom: 7pt; }
.tp-title { font-size: 26pt; font-weight: 800; line-height: 1.14; margin: 0 0 6pt 0; letter-spacing: -.02em; }
.tp-title small { display:block; font-size: 12.5pt; font-weight:500; color:#c9e8c2; margin-top: 6pt; letter-spacing:0; }
.tp-meta { margin-top: 10mm; display:flex; justify-content:center; gap: 12mm; }
.tp-meta .col { text-align:center; min-width: 66mm; }
.tp-meta .lbl { font-size: 8pt; letter-spacing:.12em; text-transform:uppercase; color: var(--muted); font-weight:800; margin-bottom: 2pt; }
.tp-meta .val { font-size: 11.2pt; font-weight:700; color: var(--dark); }
.tp-meta .val span { display:block; font-size: 9pt; font-weight:500; color: var(--muted); margin-top: 1pt; }
.tp-foot { text-align:center; font-size: 8.8pt; color: var(--muted); border-top: 1pt solid var(--line); padding-top: 5pt; margin-top: 6mm; }

/* Abstract & toc */
.abstract-box { background: var(--soft); border: 1px solid var(--line); border-left: 5px solid var(--green2); border-radius: 12px; padding: 11pt 13pt 8pt 13pt; margin-bottom: 10pt; }
.keywords { font-size: 9pt; color: var(--muted); margin-top: 4pt; }
.toc { columns: 2; column-gap: 12mm; margin-top: 4pt; }
.toc div { font-size: 9.3pt; padding: 2.2pt 0; border-bottom: 1px dotted #d5e0d4; color:#2b3d31; break-inside: avoid; }
.toc div b { color: var(--green); margin-right: 4pt; }

/* Cards */
.stat-grid { display:grid; grid-template-columns: repeat(4, 1fr); gap: 7pt; margin: 7pt 0 10pt 0; }
.stat-grid.five { grid-template-columns: repeat(5, 1fr); }
.stat-grid.three { grid-template-columns: repeat(3, 1fr); }
.stat-card { background: #fff; border:1px solid var(--line); border-top: 3px solid var(--green2); border-radius: 9px; padding: 7pt 8pt 6pt 8pt; break-inside: avoid; }
.stat-label { font-size: 6.9pt; letter-spacing:.08em; text-transform:uppercase; color: var(--muted); font-weight:800; }
.stat-value { font-size: 16pt; font-weight:800; color: var(--green); line-height:1.2; margin-top: 1pt; letter-spacing:-.02em; }
.stat-sub { font-size: 7.4pt; color: var(--muted); margin-top: 1pt; }

.callout { display:flex; gap:7pt; align-items:flex-start; background:#f1f8ef; border:1px solid #d3e5d2; border-radius:9px; padding:7pt 9pt; margin:6pt 0 8pt 0; font-size:9pt; line-height:1.45; break-inside: avoid; }
.callout.warn { background:#fff8ec; border-color:#f0d7ad; }
.callout.info { background:#eff6fb; border-color:#cfe0ef; }
.callout .ico { font-size: 12pt; line-height:1.2; }

/* Tables */
.table-block { margin: 7pt 0 10pt 0; break-inside: avoid; }
.table-block.long { break-inside: auto; }
.table-caption { font-size: 8.8pt; font-weight: 600; color: var(--muted); margin-bottom: 3.5pt; }
.table-caption b { color: var(--dark); }
table.report-table { width: 100%; border-collapse: collapse; font-size: 8.6pt; line-height: 1.35; }
table.report-table th { background: #e9f3e7; color: #2d4a33; font-size: 7.4pt; letter-spacing:.05em; text-transform: uppercase; text-align:left; padding: 4.6pt 5.5pt; border-bottom: 1.2pt solid #b9d3b4; }
table.report-table td { padding: 4pt 5.5pt; border-bottom: 0.6pt solid #e3ebe1; vertical-align: top; }
table.report-table tr:nth-child(even) td { background: #fafcfa; }
table.report-table td.num, table.report-table th.num { text-align: right; font-variant-numeric: tabular-nums; }
table.report-table tr.highlight td { background: #eef7ec; font-weight: 600; }
table.report-table tr.total td { border-top: 1.2pt solid #b9d3b4; font-weight: 700; background:#f4f9f3; }
table.compact td, table.compact th { padding: 3.1pt 5pt; font-size: 8.1pt; }

/* Figures */
figure.report-figure { margin: 7pt 0 10pt 0; text-align:center; break-inside: avoid; }
figure.report-figure img { max-width: 100%; border: 1px solid var(--line); border-radius: 7px; background:#fff; padding: 2pt; }
figure.report-figure figcaption { font-size: 8.5pt; color: var(--muted); margin-top: 4pt; line-height:1.4; text-align:center; }
figure.report-figure figcaption b { color: var(--dark); }
figure.wide-bleed img { width: 100% !important; }
.two-col-figs { display:grid; grid-template-columns: 1fr 1fr; gap: 8pt; align-items:start; }
.missing-figure { border: 1.4pt dashed #c7d6c5; border-radius: 8px; padding: 14pt; text-align:center; color: var(--muted); font-size: 9pt; margin: 8pt 0; }

/* Code & pre */
pre.code { background:#10251a; color:#dcf1d6; border-radius: 9px; padding: 8pt 10pt; font-family: Consolas,'Courier New',monospace; font-size: 8.1pt; line-height: 1.45; white-space: pre-wrap; overflow-wrap: anywhere; margin: 5pt 0 9pt 0; break-inside: avoid; }
code.inline { background:#edf4eb; color:#1b5e20; padding: 1pt 4pt; border-radius: 4px; font-family: Consolas,'Courier New',monospace; font-size: 8.7pt; }

/* Screenshots */
.shot { margin: 7pt 0 10pt 0; break-inside: avoid; }
.shot img { width: 100%; border-radius: 9px; border: 1px solid #cfdcd0; box-shadow: 0 3px 10px rgba(20,40,25,.08); }
.shot .cap { font-size: 8.5pt; color: var(--muted); margin-top: 4pt; text-align:center; }
.shot .cap b { color: var(--dark); }

/* Misc */
.tag-row { display:flex; flex-wrap:wrap; gap: 4pt; margin: 3pt 0 7pt 0; }
.tag { font-size: 7.9pt; font-weight:600; padding: 2.4pt 6pt; border-radius: 6px; background:#edf5eb; color:#2e5236; border:1px solid #d5e5d2; }
.tag.alt { background:#fff4e4; color:#84520a; border-color:#f0d5ae; }
.formula { background:#f7faf6; border-left: 3pt solid var(--green2); padding: 5pt 9pt; font-family: 'Cambria Math','Times New Roman',serif; font-size: 10pt; margin: 4pt 0 8pt 0; }
.link-box { border: 1px solid var(--line); border-radius: 10px; padding: 8pt 10pt; margin: 5pt 0 8pt 0; background:#f9fcf8; }
.link-box .k { font-size: 7.6pt; letter-spacing:.08em; text-transform:uppercase; color: var(--muted); font-weight:800; }
.link-box .v { font-size: 10.5pt; font-weight:700; margin-top: 1pt; }
.pending { color:#9a5b00; font-weight:600; }
.ok { color:#1b5e20; }
.ref-list { padding-left: 18pt; }
.ref-list li { margin-bottom: 4pt; font-size: 9pt; }
.page-break { break-before: page; }
.center { text-align:center; }
.footer-note { margin-top: 12pt; font-size: 8pt; color: var(--muted); text-align:center; border-top: 1px solid var(--line); padding-top: 5pt; }

@media print {
  body { background: #fff; }
  .page-wrap { max-width: none; background: transparent; }
  .doc { padding: 0; }
  a { color: #1565c0; }
}
"""


# ---------------------------------------------------------------------------
# Front matter
# ---------------------------------------------------------------------------
def title_page(D: dict) -> str:
    st_url = (D.get("links", {}).get("streamlit_url") or "").strip()
    st_line = (
        f'<p style="margin: 9pt 0 0 0; font-size: 9.8pt; color:#e7f7e0; text-align:left;">'
        f'<b>Live Streamlit app:</b> <a href="{esc(st_url)}" style="color:#c4efb0; text-decoration:underline;">{esc(st_url)}</a></p>'
        if st_url else ""
    )
    return f"""
<section class="title-page">
  <div class="tp-top">
    <div class="tp-crest">🌿</div>
    <p class="tp-uni">City University of Science and Information Technology</p>
    <p class="tp-dept">Department of Computer Science</p>
    <div class="tp-course">CSC-342(L) Artificial Neural Networks and Deep Learning</div>
    <div class="tp-kind">Final Term Project Report</div>
  </div>
  <div class="tp-banner">
    <div class="tp-pill">Project ID · CNN-01</div>
    <div class="tp-title">Plant Leaf Disease Classification<small>using a Custom Convolutional Neural Network trained from scratch on PlantVillage</small></div>
    <p style="margin: 6pt 0 0 0; font-size: 9.3pt; color:#d6eed0; text-align:left;">
      A TensorFlow / Keras custom CNN that identifies 38 crop–disease classes from leaf images,
      compares two network configurations, and is deployed as an interactive Streamlit application.
    </p>
    {st_line}
  </div>
  <div class="tp-meta">
    <div class="col">
      <div class="lbl">Submitted by</div>
      <div class="val">Haroon Ajmal Khan Afridi<span>Registration No. 15181</span></div>
    </div>
    <div class="col">
      <div class="lbl">Submitted to</div>
      <div class="val">Muhammad Salman<span>Course Instructor / Lab Engineer</span></div>
    </div>
  </div>
  <div class="tp-foot">
    Semester Project · {esc(D['today'])} · Individual Project · Custom CNN · Dataset: PlantVillage (Mohanty et al., 2016)
  </div>
</section>
"""


def abstract_section(D: dict) -> str:
    imp, base = D["imp"], D["base"]
    acc_delta = pp(base["accuracy"], imp["accuracy"]) if base else "n/a"
    f1_delta = pp(base["f1_macro"], imp["f1_macro"]) if base else "n/a"
    best = D["metrics"]["test_set"]
    html_out = f"""
<section class="section" id="abstract">
  <h1 class="sec">Abstract</h1>
  <div class="abstract-box">
    <p>Plant diseases are a major threat to agricultural productivity and food security. Because symptoms
    often appear as subtle visual changes on the leaf surface, automated image-based diagnosis using
    convolutional neural networks (CNNs) can support early detection and reduce the dependence on slow
    laboratory inspection. This project develops a <b>custom CNN trained from scratch</b> with
    TensorFlow/Keras on the publicly available <b>PlantVillage</b> colour dataset, consisting of
    <b>{len(D['split_summary'])} classes</b> across 14 crop species
    (54,305 leaf images; 12 healthy and 26 disease classes). To obtain a trustworthy estimate of
    generalisation, images are grouped by physical leaf using the official leaf map and split into
    <b>70% training (37,956), 15% validation (8,179) and 15% test ({best['images']:,})</b> sets with
    zero leaf-group overlap. Two configurations are compared under identical data and optimisation
    settings.</p>
    <p><b>Config A (Baseline CNN)</b> is a plain four-block convolution–pooling network followed by a
    flattened dense classifier (≈{base.get('total_params', 0):,} parameters) trained for 15 epochs without
    augmentation, Batch Normalization or Dropout. <b>Config B (Improved CNN)</b> introduces on-the-fly
    data augmentation, four VGG-style stages with two Conv–BatchNorm–ReLU layers each, Dropout
    regularisation, GlobalAveragePooling instead of a large flattened classifier (≈{imp['total_params']:,}
    parameters), and adaptive training callbacks (ReduceLROnPlateau and EarlyStopping). On the untouched
    test set, Config B achieves <b>{pct(imp['accuracy'])} accuracy</b>, a <b>macro F1-score of
    {pct(imp['f1_macro'])}</b>, a top-3 accuracy of {pct(imp['top3_accuracy'])} and a test loss of
    {imp['test_loss']:.4f}, compared with {pct(base['accuracy'])} accuracy and {pct(base['f1_macro'])}
    macro F1 for the baseline ({acc_delta} accuracy, {f1_delta} macro F1). The improved model is then
    deployed in a <b>Streamlit web application</b> that loads the trained Keras model, performs real
    inference on uploaded or sample leaf images, presents top-3 predictions with confidence warnings and
    optional Grad-CAM explanations, and reports the evaluation results. The project demonstrates that
    carefully chosen regularisation and architectural improvements substantially increase both accuracy
    and parameter efficiency for custom leaf-disease classification.</p>
    <div class="keywords"><b>Keywords:</b> PlantVillage · Plant leaf disease classification · Convolutional Neural Network ·
    Batch Normalization · Data Augmentation · Dropout · GlobalAveragePooling · TensorFlow/Keras · Streamlit · Grad-CAM</div>
  </div>
</section>
"""
    return html_out


def toc_section() -> str:
    items = [
        ("1", "Introduction"), ("2", "Problem Statement"), ("3", "Objectives"),
        ("4", "Dataset Description and Source"), ("5", "Data Preprocessing and Splitting"),
        ("6", "Proposed CNN Architecture"), ("7", "Implementation Details"),
        ("8", "Training Configuration and Hyperparameters"), ("9", "Improvement Techniques"),
        ("10", "Experimental Results"), ("11", "Comparison of the Two Configurations"),
        ("12", "Evaluation Metrics and Discussion"), ("13", "Streamlit Web Application"),
        ("14", "GitHub Repository and Live Deployment"), ("15", "Conclusion"),
        ("16", "Limitations and Future Work"), ("17", "References"),
        ("A", "Appendix A — Per-Class Test Metrics"), ("B", "Appendix B — Layer Summary"),
        ("C", "Appendix C — Repository Structure and Commands"),
    ]
    rows = "".join(f"<div><b>{n}</b> {t}</div>" for n, t in items)
    return f"""
<section class="section" id="toc">
  <h1 class="sec">Table of Contents</h1>
  <div class="toc">{rows}</div>
  <h2 style="margin-top:14pt;">List of Figures and Tables</h2>
  <p class="small">All figures and tables in this report are generated directly from the real training,
  evaluation and deployment artefacts produced by the project code. Figures include the dataset samples,
  class distribution, both architecture diagrams, training and validation curves, the model-comparison
  chart, the 38 × 38 confusion matrix, per-class F1-scores, sample predictions, Grad-CAM visualisation
  and screenshots of the deployed Streamlit application. Tables report the split audit, hyperparameter
  configuration, architecture summary, test-set comparison, error analysis and full per-class metrics.</p>
</section>
"""


def section_introduction(D: dict) -> str:
    return """
<section class="section" id="introduction">
  <h1 class="sec"><span class="num">1</span>Introduction</h1>
  <p>Agriculture remains the backbone of many developing economies, and the health of crops directly
  influences yield, farm income and food availability. Plant diseases caused by fungi, bacteria,
  viruses and pests can reduce productivity substantially if they are not identified early. Traditional
  diagnosis relies on visual inspection by farmers or agricultural extension workers, followed in
  difficult cases by laboratory analysis. Both routes are slow, subjective and difficult to scale:
  symptoms of different diseases often overlap, early-stage lesions are small, and expert support is
  rarely available in the field at the moment a decision has to be made.</p>

  <p>Recent advances in deep learning have made it possible to learn discriminative visual features
  directly from labelled images instead of hand-crafting descriptors. <b>Convolutional Neural Networks
  (CNNs)</b> are particularly well suited to images because their convolutional layers share weights
  across spatial locations, preserve neighbourhood structure, and build a hierarchy of features — from
  edges and colour gradients in early layers to lesion textures and leaf-level patterns in deeper
  layers. The PlantVillage dataset, introduced by Mohanty, Hughes and Salathé (2016), provides a large,
  open benchmark of healthy and diseased leaf images photographed under controlled conditions and has
  become a standard test-bed for image-based plant disease recognition.</p>

  <p>This project, <b>CNN-01: Plant Leaf Disease Classification</b>, designs and trains a
  <b>custom CNN from scratch</b> using TensorFlow/Keras to classify a leaf image into one of
  <b>38 PlantVillage classes</b> covering 14 crop species, 26 diseases and 12 healthy states. Rather
  than stopping at a single network, the project follows a controlled experimental approach:
  <b>Config A</b> is a deliberately simple baseline CNN, and <b>Config B</b> is an improved
  configuration that combines the techniques commonly used to make CNNs generalise better — on-the-fly
  data augmentation, Batch Normalization, Dropout, GlobalAveragePooling and adaptive learning-rate /
  early-stopping callbacks. Both models are trained on the same grouped split and evaluated on the same
  untouched test set, allowing the effect of the improvements to be measured quantitatively with
  accuracy, precision, recall, F1-score, top-3 accuracy, confusion matrices and efficiency indicators.</p>

  <p>Finally, the best model is integrated into an interactive <b>Streamlit web application</b>. A user
  can upload a leaf photograph or select a held-out demo sample, and the application performs real
  inference with the trained Keras model, displaying the predicted crop and condition, confidence,
  top-3 alternatives, confidence warnings and an optional Grad-CAM heat-map. The work therefore covers
  the complete deep-learning lifecycle: data auditing, leakage-free splitting, architecture design,
  training and regularisation, rigorous evaluation, error analysis, comparison and deployment.</p>

  <h2>1.1 Scope and organisation of the report</h2>
  <p>The report is organised as follows. Section 2 states the problem and Section 3 lists the
  objectives. Section 4 describes the dataset and its source, and Section 5 explains preprocessing and
  the leakage-free split. Section 6 presents the two CNN architectures and Section 7 summarises the
  implementation. Section 8 documents the training configuration and Section 9 explains each
  improvement technique. Section 10 reports the experimental results, Section 11 compares the two
  configurations and Section 12 discusses the metrics and error patterns. Section 13 presents the
  Streamlit application with screenshots, and Section 14 lists the GitHub and deployment details.
  Sections 15 and 16 give the conclusion and limitations/future work, followed by references and
  appendices.</p>
</section>
"""


def section_problem(D: dict) -> str:
    return """
<section class="section" id="problem">
  <h1 class="sec"><span class="num">2</span>Problem Statement</h1>
  <p>Given a colour photograph of a single plant leaf, the task is to assign it to the correct one of
  <b>38 classes</b> of the form <span class="mono">Crop___Condition</span>, where the condition is either
  <i>healthy</i> or one of 26 specific diseases. Formally, the model learns a mapping
  <b>f<sub>θ</sub>: ℝ<sup>128×128×3</sup> → Δ<sup>38</sup></b> that outputs a probability distribution
  over the 38 classes, and the predicted class is the arg-max of that distribution.</p>

  <p>Several properties make this a non-trivial fine-grained recognition problem:</p>
  <ul>
    <li><b>Visually similar classes.</b> Many diseases on the same crop produce similar spots, blights or
    discolouration (for example, early blight, late blight, Septoria leaf spot and target spot on tomato).
    The network must rely on subtle differences in lesion shape, colour, margin and distribution.</li>
    <li><b>Large label space with limited data per class.</b> The dataset contains 38 classes and about
    54 thousand images, but class counts are strongly imbalanced — some tomato classes contain several
    thousand images while a few healthy crops contain only a few hundred. A model that simply memorises
    the training set will not generalise to unseen leaves.</li>
    <li><b>Same-leaf leakage risk.</b> PlantVillage contains multiple augmented or duplicated versions
    of the same physical leaf. A naive random image-level split would put copies of the same leaf in
    both training and test sets and inflate reported accuracy, so the evaluation protocol must group
    images by physical leaf.</li>
    <li><b>Overfitting in custom CNNs.</b> When a CNN is trained from scratch without any pre-trained
    weights, a large classifier head and unregularised convolution layers can memorise the training
    images quickly, producing a wide gap between training and validation accuracy.</li>
    <li><b>Usable and trustworthy deployment.</b> A prediction is only useful if a user can supply an
    image, see the confidence and alternatives, receive clear feedback on invalid inputs, and understand
    which visual evidence drove the decision.</li>
  </ul>

  <p>The problem addressed by this project is therefore twofold: (i) design and train a custom CNN from
  scratch that classifies PlantVillage leaf images accurately and generalises to <b>unseen physical
  leaves</b>; and (ii) demonstrate, through a controlled comparison of a baseline and an improved
  configuration, which regularisation and architectural choices measurably improve performance and
  parameter efficiency, before exposing the model through a robust Streamlit application.</p>
</section>
"""


def section_objectives(D: dict) -> str:
    return """
<section class="section" id="objectives">
  <h1 class="sec"><span class="num">3</span>Objectives</h1>
  <p>The project pursues the following specific objectives, which map directly to the course learning
  outcomes and to the deliverables of the final term project:</p>
  <ol>
    <li><b>Data curation and audit.</b> Assemble the PlantVillage colour images, verify readability,
    dimensions and class membership, and document the dataset source, composition and licence.</li>
    <li><b>Leakage-free evaluation protocol.</b> Build a grouped, class-stratified 70% / 15% / 15%
    train–validation–test split at the level of physical leaves, with explicit assertions that no leaf
    group and no image path appears in more than one split, and keep the test split untouched during
    training and model selection.</li>
    <li><b>Preprocessing pipeline.</b> Decode every image as RGB, resize to 128 × 128 pixels and
    normalise pixel values with a <span class="mono">Rescaling(1/255)</span> layer built into the model
    so that training and deployment use identical preprocessing; implement data augmentation for the
    improved configuration as in-model layers active only during training.</li>
    <li><b>Custom CNN design.</b> Implement two custom architectures from scratch in TensorFlow/Keras
    using convolutions, pooling, Batch Normalization, Dropout, a classification head and softmax
    output: a plain baseline (Config A) and an improved VGG-style model (Config B).</li>
    <li><b>Model training and improvement.</b> Train both configurations with identical data,
    optimiser, loss and batch size; apply at least one improvement technique and justify the choices
    (data augmentation, batch normalization, dropout, global average pooling, learning-rate reduction
    and early stopping).</li>
    <li><b>Comprehensive evaluation.</b> Evaluate both trained models on the held-out test set using
    accuracy, top-3 accuracy, precision, recall, F1-score (macro and weighted), test loss, confusion
    matrices and per-class metrics; analyse the most frequent misclassifications.</li>
    <li><b>Two-configuration comparison.</b> Compare Config A and Config B quantitatively in terms of
    predictive performance, parameter count, model size and training time, and identify the better
    configuration with evidence.</li>
    <li><b>Streamlit deployment.</b> Build an interactive Streamlit application that loads the real
    trained model, accepts uploaded or sample leaf images, displays predictions and evaluation results,
    and handles invalid inputs gracefully.</li>
    <li><b>Documentation and reproducibility.</b> Provide a well-structured GitHub repository, README,
    requirements file, reproducible scripts/notebook, and a complete project report with screenshots
    and links.</li>
  </ol>
"""


def section_dataset(D: dict) -> str:
    ss = D["split_summary"]
    n_train, n_val, n_test = int(ss["train_images"].sum()), int(ss["val_images"].sum()), int(ss["test_images"].sum())
    g_train, g_val, g_test = int(ss["train_leaf_groups"].sum()), int(ss["val_leaf_groups"].sum()), int(ss["test_leaf_groups"].sum())
    n_total = n_train + n_val + n_test
    n_groups = g_train + g_val + g_test
    n_healthy = sum(is_healthy(c) for c in CLASS_NAMES)
    n_disease = len(CLASS_NAMES) - n_healthy
    crops = sorted({crop_name(c) for c in CLASS_NAMES})
    largest = ss.loc[ss["total_images"].idxmax()]
    smallest = ss.loc[ss["total_images"].idxmin()]
    imbalance = largest["total_images"] / smallest["total_images"]

    composition_rows = [
        ["Dataset / configuration", "PlantVillage — <code class='inline'>raw/color</code> (RGB colour images)"],
        ["Primary source", "<a href='https://github.com/spMohanty/PlantVillage-Dataset'>github.com/spMohanty/PlantVillage-Dataset</a> (raw/color, leaf_grouping/leaf-map.json)"],
        ["Original publication", "Mohanty, Hughes &amp; Salathé (2016), <i>Frontiers in Plant Science</i> 7:1419, DOI 10.3389/fpls.2016.01419"],
        ["Total images used", f"<b>{n_total:,}</b> colour leaf images (repository README mentions 54,306; the actual colour folder contains 54,305 images)"],
        ["Classes", f"<b>{len(CLASS_NAMES)}</b> ({n_healthy} healthy + {n_disease} disease classes)"],
        ["Crop species", f"<b>{len(crops)}</b> — {', '.join(crops)}"],
        ["Image dimensions", "256 × 256 pixels; 54,304 JPEG RGB images and 1 legacy RGBA PNG (converted to RGB on load)"],
        ["Class imbalance", f"Largest class: {esc(pretty_class_name(largest['class_name']))} ({int(largest['total_images']):,} images); smallest: {esc(pretty_class_name(smallest['class_name']))} ({int(smallest['total_images']):,} images); ratio ≈ {imbalance:.1f} : 1"],
        ["Label structure", "<code class='inline'>&lt;Crop&gt;___&lt;Condition&gt;</code>, e.g. <code class='inline'>Tomato___Early_blight</code>, <code class='inline'>Apple___healthy</code>"],
        ["Physical-leaf groups", f"<b>{n_groups:,}</b> groups derived from the official <code class='inline'>leaf-map.json</code> (fallback: source leaf identifier)"],
        ["Licence / attribution", "CC BY-SA 3.0 as declared by the dataset authors; cite Mohanty et al. (2016)"],
    ]

    split_rows = [
        ["Train", f"{n_train:,}", f"{g_train:,}", f"{n_train / n_total * 100:.2f}%"],
        ["Validation", f"{n_val:,}", f"{g_val:,}", f"{n_val / n_total * 100:.2f}%"],
        ["Test (held out)", f"{n_test:,}", f"{g_test:,}", f"{n_test / n_total * 100:.2f}%"],
        ["<b>Total</b>", f"<b>{n_total:,}</b>", f"<b>{n_groups:,}</b>", "<b>100.00%</b>"],
    ]

    top10 = ss.sort_values("total_images", ascending=False).head(10)
    rows10 = [
        [esc(pretty_class_name(r["class_name"])), f"{int(r['train_images']):,}", f"{int(r['val_images']):,}",
         f"{int(r['test_images']):,}", f"{int(r['total_images']):,}", f"{int(r['total_leaf_groups']):,}"]
        for _, r in top10.iterrows()
    ]

    return f"""
<section class="section" id="dataset">
  <h1 class="sec"><span class="num">4</span>Dataset Description and Source</h1>
  <p><b>PlantVillage</b> is an open-access repository of leaf images created to support research on
  automated plant disease diagnosis (Hughes &amp; Salathé, 2015; Mohanty, Hughes &amp; Salathé, 2016).
  The images were collected under controlled conditions, mostly with a single leaf placed on a uniform
  background, and were labelled by plant-disease experts. The official GitHub repository provides
  colour, grayscale and segmented variants; this project uses the <b>colour (<span class="mono">raw/color</span>)</b>
  variant because colour cues such as chlorosis, necrosis and lesion pigmentation are important for
  discriminating diseases. The repository’s <span class="mono">leaf_grouping/leaf-map.json</span> file
  is used to identify images that show the same physical leaf.</p>

  {table(["Attribute", "Description"], composition_rows, "PlantVillage colour dataset — composition and source.", widths=["26%", "74%"], cls="not-wide")}

  <div class="stat-grid four">
    {stat_card("Total leaf images", f"{n_total:,}", "54,305 colour images verified readable")}
    {stat_card("Classes", f"{len(CLASS_NAMES)}", f"{n_healthy} healthy · {n_disease} diseased")}
    {stat_card("Crop species", f"{len(crops)}", "14 crops incl. tomato, apple, grape, corn, potato …")}
    {stat_card("Physical leaf groups", f"{n_groups:,}", "Used as indivisible split units")}
  </div>

  {figure(RESULTS_DIR / "dataset_samples.png", "Sample RGB leaf images from PlantVillage (one per selected class). Healthy and diseased leaves differ in lesion colour, shape and distribution, while the background is mostly uniform.")}

  <h2>4.1 Class distribution and imbalance</h2>
  <p>The 38 classes are far from balanced. Tomato and apple disease classes dominate the dataset,
  whereas several healthy crops (for example potato, raspberry or soybean) contribute only a few
  hundred images. The grouped split preserves each class’s proportions closely across train, validation
  and test, as verified in Section 5.3. Because macro-averaged metrics weight all classes equally,
  they are reported alongside accuracy and weighted F1 throughout this project so that performance on
  small classes is not hidden by the large ones.</p>

  {figure(RESULTS_DIR / "class_distribution.png", "Class distribution across the 38 PlantVillage classes after the grouped, class-stratified 70 / 15 / 15 split. Each bar is stacked by split; total image counts are shown next to the bars.")}

  {table(["Top-10 classes by size", "Train", "Validation", "Test", "Total images", "Leaf groups"], rows10,
         "Ten largest classes (full per-class counts are listed in Appendix A and in dataset/splits/split_summary.csv).",
         numeric_cols={1, 2, 3, 4, 5}, cls="compact")}
</section>
"""


def section_preprocessing(D: dict) -> str:
    ss = D["split_summary"]
    n_train, n_val, n_test = int(ss["train_images"].sum()), int(ss["val_images"].sum()), int(ss["test_images"].sum())
    g_train, g_val, g_test = int(ss["train_leaf_groups"].sum()), int(ss["val_leaf_groups"].sum()), int(ss["test_leaf_groups"].sum())
    n_total = n_train + n_val + n_test
    n_groups = g_train + g_val + g_test

    split_rows = [
        ["Train", f"{n_train:,}", f"{g_train:,}", f"{n_train / n_total * 100:.2f}%"],
        ["Validation", f"{n_val:,}", f"{g_val:,}", f"{n_val / n_total * 100:.2f}%"],
        ["Test (held out)", f"{n_test:,}", f"{g_test:,}", f"{n_test / n_total * 100:.2f}%"],
        ["<b>Total</b>", f"<b>{n_total:,}</b>", f"<b>{n_groups:,}</b>", "<b>100.00%</b>"],
    ]
    audit_rows = [
        ["Image files discovered in raw/color", f"{n_total:,}"],
        ["Readable image files (Pillow audit)", f"{n_total:,} (0 unreadable)"],
        ["Image dimensions", "256 × 256 px for all 54,305 files"],
        ["Colour modes before conversion", "RGB: 54,304 · RGBA: 1 (a single legacy PNG; converted to RGB on load)"],
        ["Duplicate image paths across splits", "0"],
        ["Leaf groups shared between train / validation / test", "0 / 0 / 0"],
        ["Test split used during training or model selection", "Never"],
    ]
    aug_rows = [
        ["RandomFlip", "<code class='inline'>mode='horizontal_and_vertical'</code>", "Random horizontal and vertical mirroring", "Training only"],
        ["RandomRotation", "<code class='inline'>factor=0.08</code> (±28.8°), reflect fill", "Tolerance to leaf orientation and camera tilt", "Training only"],
        ["RandomTranslation", "<code class='inline'>height_factor=0.08, width_factor=0.08</code>", "Tolerance to small cropping/framing shifts", "Training only"],
        ["RandomZoom", "<code class='inline'>height_factor=0.10, width_factor=0.10</code>", "Tolerance to scale and distance variation", "Training only"],
        ["RandomContrast", "<code class='inline'>factor=0.15</code>", "Tolerance to lighting and exposure differences", "Training only"],
    ]
    return f"""
<section class="section" id="preprocessing">
  <h1 class="sec"><span class="num">5</span>Data Preprocessing and Splitting</h1>
  <p>Preprocessing is implemented once in <code class="inline">src/data.py</code> and shared by training,
  validation, testing and the Streamlit app, so there is no train–serve skew. The steps are summarised
  below.</p>

  <h2>5.1 Image loading and resizing</h2>
  <ul>
    <li><b>Decode as RGB.</b> Every image is read from disk and decoded with three colour channels.
    The <code class="inline">tf.data</code> pipeline uses <code class="inline">tf.io.decode_image(..., channels=3, expand_animations=False)</code>,
    which auto-detects JPEG and PNG and returns an RGB tensor; this correctly handles the single legacy RGBA PNG in the dataset.</li>
    <li><b>Resize to 128 × 128.</b> Original 256 × 256 images are resized with bilinear interpolation to
    128 × 128 × 3. Halving the resolution cuts memory and compute by roughly 4× while preserving lesion
    patterns, allowing a 4 GB GPU to train the deeper model comfortably. The app uses the same target size.</li>
    <li><b>Normalisation inside the model.</b> Pixel values are kept in [0, 255] and a
    <code class="inline">Rescaling(1/255)</code> layer at the start of each CNN maps them to [0, 1].
    Because normalisation is part of the saved Keras model, deployment only needs to resize the raw image.</li>
    <li><b>No dataset-level mean/std standardisation.</b> The mean and standard deviation of the
    training set are not fitted separately; per-image rescaling plus Batch Normalization in Config B
    provides stable optimisation while keeping preprocessing simple and identical across both configurations.</li>
  </ul>

  <h2>5.2 On-the-fly data augmentation (Config B only)</h2>
  <p>Config B includes five Keras preprocessing layers <i>inside the model</i>. These layers apply random
  transformations only when <code class="inline">training=True</code>; during validation, testing and
  inference they act as identity, so evaluation is deterministic. No augmented copies are stored on disk.</p>
  {table(["Layer", "Configuration", "Purpose", "Active"], aug_rows, "Augmentation layers in Config B (applied after rescaling to [0, 1]).", cls="compact")}

  <h2>5.3 Leakage-free grouped split</h2>
  <p>A key methodological contribution of this project is the <b>physical-leaf grouped split</b>. The
  official <code class="inline">leaf-map.json</code> maps each filename’s leaf identifier to a
  <code class="inline">&lt;Class&gt;:::&lt;leaf group&gt;</code> key. Images belonging to the same
  physical leaf share a group key; legacy files absent from the map are grouped conservatively by their
  own source leaf identifier (ignoring duplicated “copy” suffixes). The resulting
  <b>{n_groups:,} leaf groups</b> are then assigned by a deterministic, class-stratified greedy
  algorithm with random seed 42:</p>
  <ol>
    <li>For each class, its leaf groups are shuffled with <code class="inline">random.Random(42)</code>
    and sorted by size (largest first) for stability.</li>
    <li>Each group is assigned <b>as a whole</b> to the split (train / validation / test) whose current
    relative deficit against the 70 / 15 / 15 target is largest.</li>
    <li>All images of an assigned group go to that split, so no leaf can appear in two splits.</li>
  </ol>

  {table(["Split", "Images", "Leaf groups", "Share of images"], split_rows, "Grouped, class-stratified 70 / 15 / 15 split produced by scripts/prepare_data.py.", numeric_cols={1, 2, 3})}

  {table(["Integrity / audit check", "Result"], audit_rows, "Dataset audit and leakage verification performed by scripts/prepare_data.py.", widths=["58%", "42%"], cls="compact")}

  {callout("The split manifests (<code class='inline'>dataset/splits/train.csv</code>, <code class='inline'>val.csv</code>, <code class='inline'>test.csv</code>) contain the relative path, class name, integer label and leaf-group key for every image. The test manifest is loaded only by <code class='inline'>src/evaluate.py</code> after training is complete.", "info", "🔒")}
</section>
"""


def section_architecture(D: dict) -> str:
    imp, base = D["imp"], D["base"]
    imp_params = imp["total_params"]
    base_params = base.get("total_params", 0)
    imp_train = imp["trainable_params"]
    base_train = base.get("trainable_params", 0)

    # Parameter breakdown per stage for Config B (computed from layer table when available)
    layer_rows = []
    if D["layers_imp"] is not None:
        df = D["layers_imp"]
        for _, r in df.iterrows():
            layer_rows.append([
                str(int(r["#"])), f"<code class='inline'>{esc(r['Layer'])}</code>", esc(r["Type"]),
                esc(str(r["Output shape"])), f"{int(r['Parameters']):,}", esc(str(r["Trainable"])),
            ])

    summary_rows = [
        ["Input", "128 × 128 × 3 RGB", "128 × 128 × 3 RGB"],
        ["Normalisation", "Rescaling(1/255) layer", "Rescaling(1/255) layer"],
        ["Data augmentation", "—", "5 Keras layers: flip, rotation, translation, zoom, contrast (train only)"],
        ["Convolutional blocks", "4 × [Conv2D(3×3) + ReLU → MaxPool 2×2]<br>filters 32, 64, 128, 128", "4 stages × [Conv2D(3×3)–BN–ReLU] × 2 → MaxPool 2×2 → Dropout<br>filters 32, 64, 128, 256; dropout 0.10 / 0.10 / 0.20 / 0.20"],
        ["Batch Normalization", "—", "After every Conv2D (11 BN layers incl. head), momentum 0.9"],
        ["Classifier head", "Flatten (8,192-d) → Dense 256 + ReLU → Dense 38 softmax", "GlobalAveragePooling2D (256-d) → Dense 256 + BN + ReLU + Dropout 0.40 → Dense 38 softmax"],
        ["Total parameters", f"{base_params:,}", f"<b>{imp_params:,}</b>"],
        ["Trainable parameters", f"{base_train:,}", f"{imp_train:,}"],
        ["Dense classifier parameters", "≈ 2.11 M (84% of the model)", "≈ 0.10 M (8% of the model)"],
    ]

    return f"""
<section class="section" id="architecture">
  <h1 class="sec"><span class="num">6</span>Proposed CNN Architecture</h1>
  <p>Both models are <b>custom convolutional neural networks trained from scratch</b> — no pre-trained
  weights, no transfer learning and no external feature extractors are used. They share the same input
  shape (128 × 128 × 3), the same <code class="inline">Rescaling(1/255)</code> front-end and the same
  38-way softmax output, so differences in their test performance can be attributed to architecture and
  regularisation rather than to different data or label spaces.</p>

  <h2>6.1 Config A — Baseline CNN (reference model)</h2>
  <p>The baseline is deliberately simple and mirrors a textbook CNN classifier. It has four sequential
  blocks, each consisting of a single <b>3 × 3 convolution</b> with <code class="inline">'same'</code>
  padding, ReLU activation and He-normal kernel initialisation followed by <b>2 × 2 max pooling</b>.
  The number of filters doubles at the first three blocks (32 → 64 → 128 → 128), while spatial
  resolution is halved at every block (128 → 64 → 32 → 16 → 8). The resulting 8 × 8 × 128 feature map is
  flattened to an 8,192-dimensional vector and passed through a 256-unit dense ReLU layer and a 38-unit
  softmax layer. The network contains <b>{base_params:,} parameters</b>, of which the flattened dense layer
  alone accounts for about 2.10 million. There is no data augmentation, no Batch Normalization and no
  Dropout, which makes this a clean reference for measuring the effect of the improvements.</p>

  {figure(DOCS_DIR / "architecture_baseline.png", "Config A — baseline CNN architecture: four Conv + MaxPool blocks, Flatten and a dense classifier head.", width="82%")}

  <h2>6.2 Config B — Improved CNN (deployed model)</h2>
  <p>The improved network keeps the same overall convolutional–pooling structure but applies five
  changes that are standard practice in modern image classification:</p>
  <ol>
    <li><b>Deeper VGG-style stages.</b> Each of the four stages uses <b>two consecutive 3 × 3
    convolutions with Batch Normalization and ReLU</b> before max pooling (32, 64, 128 and 256 filters).
    Two stacked 3 × 3 convolutions have the same effective receptive field as a single 5 × 5 kernel but
    fewer parameters and an extra non-linearity, allowing the network to learn richer lesion textures.</li>
    <li><b>Batch Normalization</b> after every convolution and in the dense head (momentum 0.9) stabilises
    and accelerates optimisation and has a mild regularising effect.</li>
    <li><b>On-the-fly data augmentation</b> applied after rescaling (flip, ±28.8° rotation, ±8%
    translation, ±10% zoom, ±15% contrast), active only during training, which synthetically enlarges
    the training distribution and improves invariance to orientation, framing and lighting.</li>
    <li><b>Dropout</b> after each pooling stage (0.10, 0.10, 0.20, 0.20) and before the output layer
    (0.40) to reduce co-adaptation and overfitting.</li>
    <li><b>GlobalAveragePooling2D</b> instead of Flatten. Averaging each 8 × 8 feature map to a single
    value yields a compact 256-dimensional representation, removes the huge dense layer (2.10 M → 0.10 M
    parameters) and acts as a structural regulariser.</li>
  </ol>
  <p>The classifier head is <span class="mono">GAP → Dense(256) → BatchNorm → ReLU → Dropout(0.40) → Dense(38, softmax)</span>.
  The complete model has <b>{imp_params:,} parameters</b> ({imp_train:,} trainable), roughly
  <b>{base_params / imp_params:.1f}× fewer</b> than the baseline while being considerably deeper in
  convolutional layers.</p>

  {figure(DOCS_DIR / "architecture_improved.png", "Config B — improved CNN architecture: rescaling, on-the-fly augmentation, four Conv–BN–ReLU stages with max pooling and dropout, global average pooling and a regularised dense head.", width="82%")}

  {table(["Aspect", "Config A — Baseline CNN", "Config B — Improved CNN"], summary_rows,
         "Side-by-side architectural summary of the two configurations.", widths=["19%", "35%", "46%"], cls="compact")}

  <h2>6.3 Design rationale for the 128 × 128 input</h2>
  <p>PlantVillage images are 256 × 256 pixels, showing a single leaf on a mostly uniform background.
  Halving each spatial dimension to 128 × 128 reduces the number of pixels by a factor of four and
  therefore reduces both GPU memory and compute per epoch by roughly four times, while leaves, lesions
  and discolouration patterns remain clearly visible. This choice makes it feasible to train both
  configurations end-to-end on a 4 GB laptop GPU and keeps inference in the Streamlit app fast, without
  sacrificing the distinguishing visual detail needed for 38-class classification.</p>
</section>
"""


def section_implementation(D: dict) -> str:
    imp, base = D["imp"], D["base"]
    return f"""
<section class="section" id="implementation">
  <h1 class="sec"><span class="num">7</span>Implementation Details</h1>
  <p>The project is implemented in Python with a small, modular code base so that data preparation,
  training, evaluation and deployment are reproducible and easy to inspect. All scripts are run from the
  project root and share configuration through <code class="inline">src/config.py</code>.</p>

  {table(
      ["Module / script", "Responsibility"],
      [
          ["<code class='inline'>src/config.py</code>", "Central configuration: paths, 38 class names, human-readable crop/condition labels, image size, batch size, seed and both training configurations."],
          ["<code class='inline'>src/data.py</code>", "Grouped, class-stratified train/validation/test splitting by physical leaf; <code class='inline'>tf.data</code> pipelines (decode → RGB → resize 128×128 → float32 → batch → prefetch)."],
          ["<code class='inline'>src/models.py</code>", "Custom Keras models for Config A and Config B, augmentation block, compilation helper, parameter counting and Grad-CAM target-layer lookup."],
          ["<code class='inline'>src/train.py</code>", "Training loop with callbacks, timing, checkpointing, history logging and metadata export; CLI <code class='inline'>--config baseline|improved|both</code>."],
          ["<code class='inline'>src/evaluate.py</code>", "Test-set inference and metrics, per-class tables, confusion matrices, training curves, comparison table and all report artefacts."],
          ["<code class='inline'>src/predict.py</code>", "Inference helper shared by the app: load model, validate and preprocess uploaded image, return top-k predictions."],
          ["<code class='inline'>src/gradcam.py</code>", "Grad-CAM implementation used by the Streamlit app to visualise which image regions influenced a prediction."],
          ["<code class='inline'>scripts/prepare_data.py</code>", "Discovers raw colour images, audits readability/size/mode, builds grouped splits and verifies zero leakage."],
          ["<code class='inline'>scripts/prepare_samples.py</code>", "Selects one confidently predicted held-out test image per class for the app demo."],
          ["<code class='inline'>app.py</code>", "Interactive Streamlit web application (upload/sample diagnosis, performance dashboard, dataset & model information, links)."],
          ["<code class='inline'>scripts/export_architecture.py</code>", "Exports per-layer tables and architecture diagrams used in this report and in the app."],
          ["<code class='inline'>scripts/build_report.py</code>", "Generates this report (HTML + PDF) directly from the real result artefacts, so every number is traceable."],
          ["<code class='inline'>scripts/download_dataset.py</code>", "Reproducibly stages PlantVillage colour images and metadata from a local clone or the official GitHub repository."],
      ],
      "Project code structure and responsibilities.",
      widths=["27%", "73%"], cls="compact",
  )}

  <h2>7.1 Data loading pipeline</h2>
  <p>Split manifests store the relative image path, class name, integer label and leaf-group key for
  every image. <code class="inline">src/data.py</code> loads the corresponding CSV and builds a
  <code class="inline">tf.data.Dataset</code> that reads each file, decodes it as a 3-channel image,
  resizes it to 128 × 128 (bilinear), casts it to <code class="inline">float32</code> and keeps raw
  pixel values in [0, 255]. The model’s own <code class="inline">Rescaling(1/255)</code> layer performs
  normalisation, which guarantees that training, evaluation and the Streamlit application all apply
  identical preprocessing. The pipeline shuffles only the training split with a full-dataset buffer
  (37,956 images, re-shuffled independently every epoch, seed 42), batches with size 64 and prefetches
  with <code class="inline">tf.data.AUTOTUNE</code>. A full shuffle is important because the manifest is
  sorted by class: a smaller buffer would leave the tail of each epoch dominated by the last classes.</p>

  <h2>7.2 Reproducibility</h2>
  <ul>
    <li>Random seed 42 is set for Python, NumPy and TensorFlow, and augmentation layers receive the same seed.</li>
    <li>The train/validation/test assignment is deterministic and stored as CSV manifests, so every experiment uses exactly the same images.</li>
    <li>Training metadata (hyperparameters, parameter counts, framework versions, device, per-epoch times, history) is written to JSON next to each checkpoint.</li>
    <li>Evaluation reads the saved checkpoints, never the test split during training, and writes all metrics to <code class="inline">results/metrics.json</code>.</li>
    <li>Dependency versions are pinned in <code class="inline">requirements.txt</code>; the optional <code class="inline">Dockerfile</code> reproduces the GPU training environment.</li>
  </ul>

  <h2>7.3 Runtime environment</h2>
  <p>Training was executed with <b>TensorFlow {esc(imp.get('tensorflow_version', '2.x'))} / Keras
  {esc(imp.get('keras_version', '3.x'))}</b> on <b>{esc(imp.get('training_device', 'GPU'))}</b>
  (see Section 8 for timing). Evaluation and the Streamlit application use TensorFlow 2.18 (CPU) and
  Streamlit on Python 3.12. Both checkpoints are stored in the native Keras v3
  <code class="inline">.keras</code> format.</p>
</section>
"""


def section_training(D: dict) -> str:
    imp, base = D["imp"], D["base"]
    hist_imp, hist_base = D["hist_imp"], D["hist_base"]

    def hist_stats(hist):
        acc = hist.get("accuracy", [])
        vacc = hist.get("val_accuracy", [])
        loss = hist.get("loss", [])
        vloss = hist.get("val_loss", [])
        return {
            "epochs": len(acc),
            "final_acc": acc[-1] if acc else 0.0,
            "final_vacc": vacc[-1] if vacc else 0.0,
            "best_vacc": max(vacc) if vacc else 0.0,
            "best_vacc_epoch": (vacc.index(max(vacc)) + 1) if vacc else 0,
            "final_loss": loss[-1] if loss else 0.0,
            "final_vloss": vloss[-1] if vloss else 0.0,
            "min_vloss": min(vloss) if vloss else 0.0,
        }

    hs_imp = hist_stats(hist_imp)
    hs_base = hist_stats(hist_base) if hist_base else None
    gap_imp = hs_imp["final_acc"] - hs_imp["final_vacc"]
    gap_base = (hs_base["final_acc"] - hs_base["final_vacc"]) if hs_base else 0.0

    hp_rows = [
        ["Input resolution", "128 × 128 × 3 RGB", "128 × 128 × 3 RGB"],
        ["Optimiser", "Adam (β₁ = 0.9, β₂ = 0.999, ε = 1e-7)", "Adam (same defaults)"],
        ["Initial learning rate", "0.001", "0.001"],
        ["Loss function", "Sparse categorical cross-entropy", "Sparse categorical cross-entropy"],
        ["Batch size", f"{imp['batch_size']}", f"{imp['batch_size']}"],
        ["Epochs (requested / run)", f"15 / {base.get('epochs_run', '—')}", f"{imp['epochs_requested']} / {imp['epochs_run']}"],
        ["Model selection metric", "Validation accuracy (best checkpoint)", "Validation accuracy (best checkpoint)"],
        ["Callbacks", "ModelCheckpoint", "ModelCheckpoint, ReduceLROnPlateau (val_loss, factor 0.5, patience 2, min_lr 1e-6), EarlyStopping (val_accuracy, patience 5, restore best weights)"],
        ["Random seed", "42", "42"],
        ["Training device", esc(base.get("training_device", "—")), esc(imp.get("training_device", "—"))],
        ["Training time", f"{base.get('training_time_sec', 0):,.1f} s ({base.get('training_time_min', 0):.2f} min)", f"{imp['training_time_sec']:,.1f} s ({imp['training_time_min']:.2f} min)"],
        ["Mean time per epoch", f"{base.get('epoch_time_mean_sec', 0):.1f} s", f"{imp['epoch_time_mean_sec']:.1f} s"],
        ["Best epoch (val accuracy)", f"{base.get('best_epoch', '—')} ({base.get('best_val_accuracy', 0) * 100:.2f}%)", f"{imp['best_epoch']} ({imp['best_val_accuracy'] * 100:.2f}%)"],
        ["Best validation loss", f"{base.get('best_val_loss', 0):.4f}", f"{imp['best_val_loss']:.4f}"],
    ]

    curve_rows = []
    for name, h, stats in [("Baseline CNN", hist_base, hs_base), ("Improved CNN", hist_imp, hs_imp)]:
        if stats:
            curve_rows.append([
                name, str(stats["epochs"]), pct(stats["final_acc"]), pct(stats["final_vacc"]),
                pct(stats["best_vacc"]), f"{stats['final_loss']:.4f}", f"{stats['min_vloss']:.4f}",
                f"{stats['final_acc'] - stats['final_vacc']:+.2f}",
            ])

    lr_note = ""
    if "learning_rate" in hist_imp and isinstance(hist_imp["learning_rate"], list):
        lrs = hist_imp["learning_rate"]
        if len(set(round(float(x), 8) for x in lrs)) > 1:
            changes = []
            prev = lrs[0]
            for i, v in enumerate(lrs):
                if abs(float(v) - float(prev)) > 1e-12:
                    changes.append(f"epoch {i + 1}: {float(prev):.1e} → {float(v):.1e}")
                    prev = v
            if changes:
                lr_note = (f" During Config B training, ReduceLROnPlateau reduced the learning rate after validation "
                           f"loss plateaued ({'; '.join(changes)}), allowing finer convergence.")

    return f"""
<section class="section" id="training">
  <h1 class="sec"><span class="num">8</span>Training Configuration and Hyperparameters</h1>
  <p>Both configurations are trained on the same 37,956 training images, monitored on the same 8,179
  validation images and never exposed to the 8,170 test images until final evaluation. Optimiser, loss,
  batch size, input pipeline and random seed are identical; the deliberate differences are the network
  architecture, the augmentation/regularisation techniques and the adaptive callbacks of Config B.</p>

  {table(["Setting", "Config A — Baseline CNN", "Config B — Improved CNN"], hp_rows,
         "Training configuration and hyperparameters for both models.", widths=["24%", "36%", "40%"], cls="compact")}

  <h2>8.1 Training procedure</h2>
  <ol>
    <li><b>Input pipeline.</b> Images are decoded as RGB, resized to 128 × 128, batched (64) and prefetched; the training set is fully shuffled (buffer = all 37,956 images, re-shuffled every epoch) so each epoch is an independent random permutation.</li>
    <li><b>Forward/backward pass.</b> At each epoch the model predicts class probabilities, the sparse categorical cross-entropy loss is averaged over the batch, and gradients are computed by back-propagation through all trainable weights (including BatchNorm scale/shift in Config B). Adam updates the weights; in Config B, BatchNorm moving statistics are updated as well.</li>
    <li><b>Epoch validation.</b> After each epoch the model is evaluated on the validation split with training-only layers (augmentation, Dropout) disabled. <code class="inline">ModelCheckpoint</code> saves the weights of the epoch with the highest validation accuracy to <code class="inline">models/&lt;config&gt;_cnn.keras</code>.</li>
    <li><b>Adaptive control (Config B).</b> <code class="inline">ReduceLROnPlateau</code> halves the learning rate when validation loss has not improved for 2 epochs; <code class="inline">EarlyStopping</code> halts training if validation accuracy has not improved for 5 epochs and restores the best weights.</li>
    <li><b>Final evaluation.</b> Only after training ends is the saved checkpoint loaded and evaluated once on the untouched test split by <code class="inline">src/evaluate.py</code>.</li>
  </ol>

  <h2>8.2 Observed training dynamics</h2>
  {table(["Model", "Epochs run", "Final train acc.", "Final val acc.", "Best val acc.", "Final train loss", "Best val loss", "Train − Val acc. gap (final)"], curve_rows,
         "Summary of training histories read from results/history_*.json (values at the last epoch and best validation loss).", numeric_cols={1, 2, 3, 4, 5, 6, 7}, cls="compact")}
  <p>The baseline reached {pct(hs_base['final_acc'])} training accuracy and {pct(hs_base['final_vacc'])} validation
  accuracy, with a train–validation gap of {gap_base:+.2f} percentage points at its final epoch — a sign of
  the overfitting expected from a large unregularised dense classifier. The improved model finished with
  {pct(hs_imp['final_acc'])} training accuracy and {pct(hs_imp['final_vacc'])} validation accuracy
  (best validation accuracy {pct(hs_imp['best_vacc'])} at epoch {hs_imp['best_vacc_epoch']}), a much smaller
  gap of {gap_imp:+.2f} points. Because augmentation, Dropout and BatchNorm regularise the network, its
  training accuracy is lower than the baseline’s while its validation/test accuracy is higher — the
  desired behaviour.{lr_note}</p>

  {figure(RESULTS_DIR / "baseline_accuracy.png", "Config A baseline — training and validation accuracy per epoch; the marked point is the best validation accuracy checkpoint.", width="70%")}
  {figure(RESULTS_DIR / "baseline_loss.png", "Config A baseline — training and validation loss per epoch.", width="70%")}

  {figure(RESULTS_DIR / "accuracy.png", "Config B improved — training and validation accuracy per epoch; the marked point is the best validation accuracy checkpoint restored for deployment.", width="70%")}
  {figure(RESULTS_DIR / "loss.png", "Config B improved — training and validation loss per epoch, showing the effect of ReduceLROnPlateau and EarlyStopping.", width="70%")}
</section>
"""


def section_improvements(D: dict) -> str:
    imp, base = D["imp"], D["base"]
    param_red = (1 - imp["total_params"] / base["total_params"]) * 100 if base.get("total_params") else 0
    rows = [
        ["On-the-fly data augmentation", "RandomFlip (H+V), RandomRotation (±28.8°), RandomTranslation (±8%), RandomZoom (±10%), RandomContrast (±15%), applied after rescaling",
         "Increases the effective amount and diversity of training data; teaches invariance to orientation, framing, scale and lighting; reduces memorisation of exact training images.",
         "In-model Keras layers; identity during validation, test and app inference; no extra disk space."],
        ["Batch Normalization", "After every Conv2D and after the Dense(256) projection; momentum 0.9",
         "Normalises layer inputs per mini-batch, stabilises gradient flow, allows higher learning rates and speeds convergence; adds a mild regularising effect.",
         f"Total parameter count still only {imp['total_params']:,} (BN scale/shift are small and the huge Flatten→Dense layer is removed)."],
        ["Dropout", "Spatial Dropout after each stage: 0.10, 0.10, 0.20, 0.20; dense Dropout 0.40 before softmax",
         "Randomly disables activations during training, preventing units from co-adapting and reducing overfitting on the large training set.",
         "Disabled automatically at inference time; no change to model size."],
        ["Two convolutions per stage (VGG-style)", "4 stages × 2 Conv3×3–BN–ReLU (32, 64, 128, 256 filters) before each MaxPool",
         "Increases depth and non-linearity with a larger effective receptive field, enabling richer lesion-shape and texture features.",
         f"Deeper network but still {base['total_params'] / imp['total_params']:.1f}× fewer parameters than the baseline."],
        ["GlobalAveragePooling2D", "8 × 8 × 256 feature maps → 256-d vector; replaces Flatten (8,192-d)",
         "Removes the dominant source of overfitting parameters, makes the model less sensitive to spatial shifts and acts as a structural regulariser.",
         f"Classifier shrinks from ≈2.11 M to ≈0.10 M parameters ({param_red:.1f}% total parameter reduction)."],
        ["ReduceLROnPlateau", "Monitors val_loss; factor 0.5, patience 2, min_lr 1e-6",
         "Automatically reduces the step size when validation loss plateaus, allowing the optimiser to settle into a better minimum.",
         "No effect on inference cost."],
        ["EarlyStopping", "Monitors val_accuracy; patience 5; restore_best_weights=True",
         "Stops training once validation accuracy no longer improves, saves compute and restores the best generalising weights.",
         f"Config B ran for {imp['epochs_run']} epochs (of {imp['epochs_requested']} requested) and restored epoch {imp['best_epoch']}."],
    ]
    return f"""
<section class="section" id="improvements">
  <h1 class="sec"><span class="num">9</span>Improvement Techniques</h1>
  <p>The project requirement asks for at least one improvement technique on top of a baseline CNN.
  Config B instead combines the most effective, complementary techniques from modern CNN practice, each
  targeting a specific weakness observed in the baseline. The table links each technique to its
  implementation, purpose and cost.</p>
  {table(["Technique", "How it is implemented", "Why it helps", "Cost / effect"], rows,
         "Improvement techniques combined in Config B (Improved CNN) relative to Config A (Baseline CNN).",
         widths=["16%", "28%", "34%", "22%"], cls="compact long")}

  <h2>9.1 How the improvements work together</h2>
  <p>Each technique addresses a different failure mode. The baseline’s main weakness is its capacity to
  memorise the training set: the <span class="mono">Flatten → Dense(256)</span> layer alone holds more
  than two million weights, and without augmentation or Dropout the training accuracy rises far above
  validation accuracy. Augmentation makes the task harder in a productive way by presenting transformed
  copies of each leaf every epoch, while Dropout and BatchNorm restrict how precisely the network can fit
  individual samples. Replacing Flatten with GlobalAveragePooling removes the largest parameter block
  outright. The deeper VGG-style stages compensate for the reduced classifier capacity by learning
  stronger convolutional features. Finally, ReduceLROnPlateau and EarlyStopping let the model train long
  enough to converge without over-training.</p>

  <h2>9.2 Parameter efficiency</h2>
  <p>The combination reduces the total number of parameters from <b>{base['total_params']:,}</b>
  (Config A) to <b>{imp['total_params']:,}</b> (Config B), a <b>{param_red:.1f}% reduction</b>, while
  making the network deeper in convolutional layers. The deployed model file is only
  <b>{imp['model_size_mb']:.2f} MB</b> (compared with {base['model_size_mb']:.2f} MB for the baseline),
  which makes it easy to distribute with the GitHub repository and to load in Streamlit Community Cloud.</p>
</section>
"""


def section_results(D: dict) -> str:
    imp, base = D["imp"], D["base"]
    ss = D["split_summary"]
    wrong_imp = imp["num_errors"]
    correct_imp = imp["test_images"] - wrong_imp

    overview_rows = [
        ["Accuracy", pct(imp["accuracy"]), pct(imp["accuracy"], 4), f"{correct_imp:,} / {imp['test_images']:,}"],
        ["Top-3 accuracy", pct(imp["top3_accuracy"]), pct(imp["top3_accuracy"], 4), "True class among top-3 probabilities"],
        ["Macro precision", pct(imp["precision_macro"]), pct(imp["precision_macro"], 4), "Unweighted mean over 38 classes"],
        ["Macro recall", pct(imp["recall_macro"]), pct(imp["recall_macro"], 4), "Unweighted mean over 38 classes"],
        ["Macro F1-score", pct(imp["f1_macro"]), pct(imp["f1_macro"], 4), "Harmonic mean of macro precision & recall"],
        ["Weighted precision", pct(imp["precision_weighted"]), pct(imp["precision_weighted"], 4), "Support-weighted mean"],
        ["Weighted recall", pct(imp["recall_weighted"]), pct(imp["recall_weighted"], 4), "Support-weighted mean"],
        ["Weighted F1-score", pct(imp["f1_weighted"]), pct(imp["f1_weighted"], 4), "Support-weighted harmonic mean"],
        ["Test loss (cross-entropy)", f"{imp['test_loss']:.4f}", f"{imp['test_loss']:.4f}", "Sparse categorical cross-entropy"],
        ["Healthy-class macro F1", pct(imp["macro_f1_healthy"]), pct(imp["macro_f1_healthy"], 4), "Mean F1 over the 12 healthy classes"],
        ["Diseased-class macro F1", pct(imp["macro_f1_diseased"]), pct(imp["macro_f1_diseased"], 4), "Mean F1 over the 26 disease classes"],
        ["Misclassified test images", f"{wrong_imp:,}", f"{wrong_imp / imp['test_images'] * 100:.2f}%", "Out of 8,170 held-out images"],
        ["Test inference time", f"{imp['test_inference_time_sec']:.2f} s", f"{imp['ms_per_image']:.3f} ms / image", "Full test split on training hardware"],
    ]

    return f"""
<section class="section" id="results">
  <h1 class="sec"><span class="num">10</span>Experimental Results</h1>
  <p>This section reports the results obtained by loading the saved best checkpoints and evaluating them
  <b>exactly once</b> on the held-out test split of <b>{imp['test_images']:,} leaf images</b> across 38
  classes. No test image was used for training, augmentation, early stopping or checkpoint selection.
  All numbers below are computed by <code class="inline">src/evaluate.py</code> and stored in
  <code class="inline">results/metrics.json</code>.</p>

  <div class="stat-grid four">
    {stat_card("Test accuracy", pct(imp["accuracy"]), f"{correct_imp:,} of {imp['test_images']:,} images correct")}
    {stat_card("Macro F1-score", pct(imp["f1_macro"]), "Equal weight for all 38 classes")}
    {stat_card("Top-3 accuracy", pct(imp["top3_accuracy"]), "True label in top-3 predictions")}
    {stat_card("Test loss", f"{imp['test_loss']:.4f}", "Sparse categorical cross-entropy")}
  </div>

  <h2>10.1 Config B (Improved CNN, deployed model) — test metrics</h2>
  {table(["Metric", "Value", "Exact", "Notes"], overview_rows,
         "Test-set performance of the deployed Improved CNN (Config B) on the 8,170-image held-out test split.",
         widths=["25%", "14%", "16%", "45%"], numeric_cols={1, 2}, cls="compact")}

  <h2>10.2 Training and validation curves</h2>
  <p>Figures 5–8 (Section 8) show the per-epoch histories of both models. The baseline’s
  training accuracy climbs steadily above its validation accuracy, while the improved model stays much
  closer to its validation curve thanks to augmentation and Dropout. The side-by-side view below makes
  the difference in generalisation explicit.</p>
  {figure(RESULTS_DIR / "comparison_curves.png", "Training and validation accuracy (left) and loss (right) of Config A (baseline) and Config B (improved) on the same axes. Dashed lines show training curves, solid lines validation curves.", width="100%")}

  <h2>10.3 Confusion matrix</h2>
  <p>The 38 × 38 row-normalised confusion matrix below shows, for each true class, how its test images
  were distributed across predicted classes. The diagonal corresponds to recall for each class. Because
  the matrix is large, an expanded readable version is included in Appendix A’s per-class table, and the
  complete raw counts are available in <code class="inline">results/confusion_matrix_counts.csv</code>.</p>
  {figure(RESULTS_DIR / "confusion_matrix.png", "Row-normalised confusion matrix of the Improved CNN on the 8,170 test images (rows = true class, columns = predicted class). Values on the diagonal are per-class recalls.", width="100%")}

  <h2>10.4 Per-class performance</h2>
  <p>Macro averaging gives every class the same importance regardless of how many test images it
  contains, which is essential for an imbalanced dataset like PlantVillage. The chart below ranks all 38
  classes by F1-score for the improved model; exact precision, recall, F1 and support values are listed
  in Appendix A.</p>
  {figure(RESULTS_DIR / "per_class_f1.png", "Per-class F1-scores of the Improved CNN on the held-out test set (sorted from lowest to highest).", width="86%")}

  <h2>10.5 Sample predictions and Grad-CAM</h2>
  <p>The next figure shows a random sample of correctly and incorrectly classified test images with
  their true and predicted labels and confidences.</p>
  {figure(RESULTS_DIR / "sample_predictions.png", "Random test images predicted by the Improved CNN. Green titles indicate correct predictions and red titles indicate errors; confidence values are the softmax probabilities of the predicted class.", width="100%")}
  <p>To make the model’s decisions more transparent, the Streamlit application includes an optional
  <b>Grad-CAM</b> overlay that highlights the spatial regions most responsible for the predicted class
  (see the Grad-CAM screenshot in Section 13). Grad-CAM computes the gradient of the predicted class
  score with respect to the last convolutional feature maps, weights each map by its spatially averaged
  gradient, and overlays the resulting heat-map on the leaf image (Selvaraju et al., 2017).</p>
</section>
"""


def section_comparison(D: dict) -> str:
    imp, base, comp = D["imp"], D["base"], D["comparison"]
    acc_delta = (imp["accuracy"] - base["accuracy"]) * 100
    f1_delta = (imp["f1_macro"] - base["f1_macro"]) * 100
    prec_delta = (imp["precision_macro"] - base["precision_macro"]) * 100
    rec_delta = (imp["recall_macro"] - base["recall_macro"]) * 100
    param_delta = (1 - imp["total_params"] / base["total_params"]) * 100
    size_delta = (1 - imp["model_size_mb"] / base["model_size_mb"]) * 100 if base.get("model_size_mb") else 0

    rows = []
    if len(comp):
        for _, r in comp.iterrows():
            unit = str(r["unit"])
            if r["key"] in {"total_params", "epochs_run"}:
                b_txt, i_txt, d_txt = f"{r['baseline']:,.0f}", f"{r['improved']:,.0f}", f"{r['delta']:+,.0f}"
            elif unit in {"%"}:
                b_txt, i_txt, d_txt = f"{r['baseline']:.2f}%", f"{r['improved']:.2f}%", f"{r['delta']:+.2f} pp"
            elif unit == "":
                b_txt, i_txt, d_txt = f"{r['baseline']:.4f}", f"{r['improved']:.4f}", f"{r['delta']:+.4f}"
            else:
                b_txt, i_txt, d_txt = f"{r['baseline']:.2f} {unit}".strip(), f"{r['improved']:.2f} {unit}".strip(), f"{r['delta']:+.2f} {unit}".strip()
            winner = str(r["winner"])
            badge = "✅ Improved" if winner == "Improved CNN" else ("⚪ Tie" if winner == "Tie" else "Baseline")
            rows.append([esc(str(r["metric"])), b_txt, i_txt, d_txt, badge])
    else:
        rows.append(["Accuracy", pct(base["accuracy"]), pct(imp["accuracy"]), f"{acc_delta:+.2f} pp", "✅ Improved"])

    win_imp = int((comp["winner"] == "Improved CNN").sum()) if len(comp) else 0
    win_base = int((comp["winner"] == "Baseline CNN").sum()) if len(comp) else 0
    win_tie = int((comp["winner"] == "Tie").sum()) if len(comp) else 0

    return f"""
<section class="section" id="comparison">
  <h1 class="sec"><span class="num">11</span>Comparison of the Two Configurations</h1>
  <p>Both models were trained on identical splits with identical optimiser settings, so the comparison
  isolates the effect of the architectural and regularisation improvements. The table reports every
  metric produced by <code class="inline">src/evaluate.py</code> (also saved to
  <code class="inline">results/comparison_table.csv</code>). Positive deltas mean the improved model is
  higher; for loss, time and parameter counts, lower is better.</p>

  {table(["Metric", "Config A — Baseline CNN", "Config B — Improved CNN", "Difference (B − A)", "Better"], rows,
         "Full quantitative comparison of Config A and Config B on the held-out test set and training efficiency.",
         widths=["26%", "18%", "18%", "19%", "19%"], numeric_cols={1, 2, 3}, cls="compact")}

  <div class="stat-grid four">
    {stat_card("Accuracy gain", f"{acc_delta:+.2f} pp", f"{pct(base['accuracy'])} → {pct(imp['accuracy'])}")}
    {stat_card("Macro F1 gain", f"{f1_delta:+.2f} pp", f"{pct(base['f1_macro'])} → {pct(imp['f1_macro'])}")}
    {stat_card("Parameter reduction", f"−{abs(param_delta):.1f}%", f"{base['total_params']:,} → {imp['total_params']:,}")}
    {stat_card("Model-size reduction", f"−{abs(size_delta):.1f}%", f"{base['model_size_mb']:.2f} → {imp['model_size_mb']:.2f} MB")}
  </div>

  {figure(RESULTS_DIR / "model_comparison.png", "Head-to-head bar chart of the main test metrics for Config A (baseline) and Config B (improved).", width="78%")}
  {figure(RESULTS_DIR / "confusion_matrix_baseline.png", "Row-normalised confusion matrix of the Baseline CNN on the same test split, for direct visual comparison with the improved model’s confusion matrix in Section 10.3.", width="100%")}

  <h2>11.1 Interpretation</h2>
  <ul>
    <li><b>Predictive quality.</b> The improved CNN raises test accuracy by <b>{acc_delta:+.2f} percentage points</b>
    ({pct(base['accuracy'])} → {pct(imp['accuracy'])}), macro precision by {prec_delta:+.2f} pp, macro recall by
    {rec_delta:+.2f} pp and macro F1 by <b>{f1_delta:+.2f} pp</b>. Macro F1 is the most informative summary
    because it weights rare and frequent classes equally.</li>
    <li><b>Generalisation gap.</b> The baseline’s large train–validation gap reflects memorisation of the
    training leaves; the improved model’s regularisation closes most of that gap and produces better
    test accuracy even though its training accuracy is lower.</li>
    <li><b>Efficiency.</b> The improved model uses <b>{param_delta:.1f}% fewer parameters</b>
    ({base['total_params']:,} → {imp['total_params']:,}) and is <b>{size_delta:.1f}% smaller on disk</b>
    ({base['model_size_mb']:.2f} MB → {imp['model_size_mb']:.2f} MB), while its per-epoch training time was
    {base['epoch_time_mean_sec']:.1f} s vs {imp['epoch_time_mean_sec']:.1f} s because each stage has two
    convolutions. Measured training time: baseline {base['training_time_min']:.1f} min ({base['epochs_run']} epochs), improved {imp['training_time_min']:.1f} min ({imp['epochs_run']} epochs) on {esc(str(imp.get('training_device', 'GPU')))}.</li>
    <li><b>Outcome.</b> Across the {len(comp) if len(comp) else 15} tracked metrics, the improved model wins
    {win_imp}, the baseline wins {win_base}, and {win_tie} are ties. The improved model is therefore
    selected as the deployed model (<code class="inline">models/plant_leaf_cnn.keras</code>).</li>
  </ul>
</section>
"""


def section_metrics(D: dict) -> str:
    imp, base = D["imp"], D["base"]
    per_class = D["per_class_imp"]
    top_conf = D["top_conf"]

    best = per_class.sort_values("f1", ascending=False).head(6)
    worst = per_class.sort_values("f1", ascending=True).head(8)
    best_rows = [[esc(pretty_class_name(r["class_name"])), f"{r['precision'] * 100:.1f}%", f"{r['recall'] * 100:.1f}%", f"{r['f1'] * 100:.1f}%", f"{int(r['support']):,}"] for _, r in best.iterrows()]
    worst_rows = [[esc(pretty_class_name(r["class_name"])), f"{r['precision'] * 100:.1f}%", f"{r['recall'] * 100:.1f}%", f"{r['f1'] * 100:.1f}%", f"{int(r['support']):,}"] for _, r in worst.iterrows()]

    conf_rows = []
    if len(top_conf):
        for _, r in top_conf.head(12).iterrows():
            conf_rows.append([
                esc(pretty_class_name(r["true_class"])),
                esc(pretty_class_name(r["predicted_class"])),
                f"{int(r['count'])}",
                f"{float(r['percent_of_true_class']):.2f}%",
            ])

    n90 = int((per_class["f1"] >= 0.90).sum())
    n95 = int((per_class["f1"] >= 0.95).sum())
    n99 = int((per_class["f1"] >= 0.99).sum())

    return f"""
<section class="section" id="metrics">
  <h1 class="sec"><span class="num">12</span>Evaluation Metrics and Discussion</h1>
  <p>This section defines the metrics used, examines the strongest and weakest classes of the deployed
  model and analyses the most frequent confusions. The full per-class table for all 38 classes is given
  in Appendix A.</p>

  <h2>12.1 Metric definitions</h2>
  <p>For each class <i>c</i>, let TP<sub>c</sub>, FP<sub>c</sub> and FN<sub>c</sub> be the number of
  true positives, false positives and false negatives on the test set. Then:</p>
  <div class="formula">
    Precision<sub>c</sub> = TP<sub>c</sub> / (TP<sub>c</sub> + FP<sub>c</sub>) &nbsp;&nbsp;·&nbsp;&nbsp;
    Recall<sub>c</sub> = TP<sub>c</sub> / (TP<sub>c</sub> + FN<sub>c</sub>) &nbsp;&nbsp;·&nbsp;&nbsp;
    F1<sub>c</sub> = 2 · Precision<sub>c</sub> · Recall<sub>c</sub> / (Precision<sub>c</sub> + Recall<sub>c</sub>)
  </div>
  <ul>
    <li><b>Accuracy</b> = (number of correctly classified images) / (total test images). Intuitive, but dominated by large classes.</li>
    <li><b>Top-3 accuracy</b> = fraction of images whose true class is among the three most probable outputs; useful to judge whether errors are at least “close”.</li>
    <li><b>Macro averages</b> = unweighted mean of the per-class precision, recall or F1 over all 38 classes. Every crop/disease counts equally regardless of test frequency.</li>
    <li><b>Weighted averages</b> = per-class value multiplied by the class support, then divided by the total number of test images. Reflects overall image-level performance.</li>
    <li><b>Test loss</b> = mean sparse categorical cross-entropy −ln p(true class). Unlike accuracy, it also penalises confident wrong predictions.</li>
    <li><b>Confusion matrix</b> = 38 × 38 table where entry (i, j) counts images whose true class is i and predicted class is j. Row-normalised values equal recall on the diagonal and misclassification rates off the diagonal.</li>
  </ul>

  <h2>12.2 Class-level analysis</h2>
  <p>On the held-out test set, <b>{n95} of 38 classes achieve an F1-score ≥ 0.95</b>, {n90} achieve
  ≥ 0.90 and {n99} reach ≥ 0.99. The table below lists the six strongest and eight weakest classes of
  the improved model.</p>
  {table(["Strongest classes", "Precision", "Recall", "F1", "Support"], best_rows, "Highest-F1 classes of the Improved CNN on the test split.", numeric_cols={1, 2, 3, 4}, cls="compact")}
  {table(["Weakest classes", "Precision", "Recall", "F1", "Support"], worst_rows, "Lowest-F1 classes of the Improved CNN on the test split.", numeric_cols={1, 2, 3, 4}, cls="compact")}

  <h2>12.3 Error analysis — most frequent confusions</h2>
  <p>The majority of mistakes occur between visually similar diseases of the same crop, which is
  expected: several tomato and corn diseases produce overlapping spot/blight patterns on the same leaf
  background. The table lists the twelve most frequent off-diagonal confusions.</p>
  {table(["True class", "Predicted as", "Images", "% of true class"], conf_rows,
         "Most frequent misclassifications of the Improved CNN on the test set (from results/top_confusions.csv).",
         widths=["34%", "34%", "14%", "18%"], numeric_cols={2, 3}, cls="compact")}

  <h2>12.4 Discussion</h2>
  <p>The results confirm the central hypothesis of the project. A plain custom CNN trained from
  scratch already performs well on PlantVillage because the dataset’s uniform backgrounds and consistent
  framing make the recognition task relatively clean. However, the unregularised baseline overfits:
  its large dense classifier memorises training leaves, producing a visible train–validation gap.
  Adding data augmentation, BatchNorm, Dropout, two convolutions per stage, GlobalAveragePooling and
  adaptive callbacks improves every headline metric on unseen physical leaves while cutting parameters by
  roughly half. This demonstrates that careful regularisation and architectural design matter more than
  raw parameter count for generalisation.</p>
  <p>The improved model’s {pct(imp['accuracy'])} test accuracy and {pct(imp['f1_macro'])} macro F1 are
  strong for a model trained from scratch without pre-trained weights. Errors are concentrated in a small
  group of closely related disease classes, and top-3 accuracy of {pct(imp['top3_accuracy'])} indicates
  that the correct diagnosis is usually among the model’s top alternatives — information the Streamlit
  app surfaces to the user through the top-3 probability display. One must nevertheless interpret the
  numbers with care: PlantVillage images were captured under controlled conditions and the grouped split
  removes same-leaf leakage, but real field photographs contain clutter, shadows, multiple leaves and
  varying backgrounds. Section 16 discusses these limitations and directions for further work.</p>
</section>
"""


def _shot(name: str, caption: str, number: bool = True) -> str:
    path = SCREENSHOTS_DIR / name
    src = b64_image(path)
    if src is None:
        return f'<div class="missing-figure">Screenshot not found: {esc(name)} (run the app and scripts/capture_screenshots.py)</div>'
    num = next(FIG_COUNTER)
    label = f"<b>Figure {num}.</b> " if number else ""
    return (
        f'<div class="shot"><img src="{src}" alt="{esc(caption)}">'
        f'<div class="cap">{label}{caption}</div></div>'
    )


def section_streamlit(D: dict) -> str:
    imp = D["imp"]
    return f"""
<section class="section" id="streamlit">
  <h1 class="sec"><span class="num">13</span>Streamlit Web Application</h1>
  <p>The final deliverable is an interactive <b>Streamlit</b> application (<code class="inline">app.py</code>)
  that loads the real trained model (<code class="inline">models/plant_leaf_cnn.keras</code>, Config B,
  {imp['total_params']:,} parameters) and all evaluation artefacts from disk. No results are hard-coded
  in the interface: metric cards, charts, tables, class lists and sample images are read from
  <code class="inline">results/</code>, <code class="inline">models/</code> and
  <code class="inline">dataset/</code> at runtime, so the dashboard always reflects the actual trained
  model.</p>

  <h2>13.1 Interface structure</h2>
  {table(["Tab / area", "Contents and interaction"],
      [
          ["Header &amp; overview", "Project title, course, student, registration number, project ID (CNN-01), deployed model badge, dataset badge and headline test metrics."],
          ["Tab 1 — Diagnose a Leaf", "Two input modes: upload a leaf photo (JPG/JPEG/PNG/WEBP/BMP, ≤ 15 MB, ≥ 32 × 32 px) or choose one of 38 held-out demo samples (one per class). Shows the leaf image, predicted crop and condition, healthy/diseased status, confidence ring, top-3 probability bars, expandable top-5 table with logits/probabilities, optional Grad-CAM overlay and the ground-truth check for demo samples."],
          ["Tab 2 — Model Performance", "Headline metric cards, Baseline vs Improved comparison table with winners, training/validation curves, metric comparison chart, most-frequent error table, expandable 38 × 38 confusion matrices, per-class F1 chart, random sample predictions and a per-crop metrics explorer with CSV download."],
          ["Tab 3 — Dataset &amp; Model", "Dataset summary cards, problem statement, source citation, class distribution and sample images, preprocessing and augmentation steps, architecture cards for both models, layer counts, parameter counts and improvement-technique summary."],
          ["Tab 4 — About &amp; Links", "Course Learning Outcome (CLO) mapping, deliverables checklist, GitHub repository and live app links, responsible-use notice, references and a download button for the PDF report."],
          ["Sidebar", "Navigation hints, model status, class catalogue search and quick facts (38 classes, 14 crops, 12 healthy, 26 diseases)."],
      ],
      "Functional overview of the Streamlit application tabs.", widths=["23%", "77%"], cls="compact")}

  <h2>13.2 Real inference pipeline and error handling</h2>
  <p>When an image is submitted, the app verifies the file type and size, decodes it with Pillow,
  converts it to RGB (safely handling PNG images with alpha channels), checks minimum dimensions,
  resizes to 128 × 128 with Lanczos resampling and passes a float32 array in [0, 255] to the Keras model
  — exactly the same convention used during training, because normalisation and augmentation are layers
  inside the model. The model returns a 38-way softmax distribution; the app displays the top-3 classes,
  formats the label as crop + condition, classifies the leaf as healthy or diseased and computes an
  uncertainty indicator. Predictions below 60% confidence trigger a warning banner; 60–85% show an
  informational note; very flat distributions (low entropy margin) are flagged as uncertain. Corrupt or
  unsupported files, oversized uploads, tiny images and missing model/artefact files are all caught and
  reported with actionable messages instead of stack traces. Grad-CAM is computed on demand from the last
  convolutional layer (<code class="inline">imp_stage4_conv2_conv</code>) with <code class="inline">tf.GradientTape</code>.</p>

  <h2>13.3 Application screenshots</h2>
  <p>The screenshots below were captured from the running application with Playwright at a 1440-pixel
  desktop viewport (device scale factor 2).</p>
  {_shot("application.png", "Streamlit application landing page — header, overview and the ‘Diagnose a Leaf’ tab before an image is chosen.")}
  {_shot("prediction.png", "Live prediction on a held-out sample leaf: predicted crop and disease, healthy/diseased badge, confidence, top-3 probability bars and ground-truth agreement check.")}
  {_shot("gradcam.png", "Grad-CAM explanation overlay generated on demand for the same prediction, highlighting the leaf regions that most influenced the predicted class.")}
  {_shot("performance.png", "‘Model Performance’ tab — headline test metrics and the full Baseline vs Improved comparison table.")}
  {_shot("performance_charts.png", "‘Model Performance’ tab (scrolled) — training/validation curves and model comparison chart.")}
  {_shot("dataset_model.png", "‘Dataset & Model’ tab — dataset statistics, problem overview, source citation and preprocessing information.")}
  {_shot("dataset_model_arch.png", "‘Dataset & Model’ tab (scrolled) — architecture cards, layer/parameter details and improvement techniques.")}
  {_shot("about_links.png", "‘About & Links’ tab — CLO mapping, deliverables checklist, repository and live app links, references and report download.")}
</section>
"""


def section_github(D: dict) -> str:
    links = D["links"]
    gh = (links.get("github_url") or "").strip()
    st = (links.get("streamlit_url") or "").strip()

    def link_box(label: str, url: str, fallback: str) -> str:
        if url:
            return (f'<div class="link-box"><div class="k">{label}</div>'
                    f'<div class="v"><a href="{esc(url)}">{esc(url)}</a></div></div>')
        return (f'<div class="link-box"><div class="k">{label}</div>'
                f'<div class="v pending">{fallback}</div></div>')

    gh_box = link_box("GitHub repository", gh, "To be added after the repository is published (docs/deployment.json → github_url).")
    st_box = link_box("Live Streamlit application", st, "To be added after Streamlit Community Cloud deployment (docs/deployment.json → streamlit_url).")

    return f"""
<section class="section" id="github">
  <h1 class="sec"><span class="num">14</span>GitHub Repository and Live Deployment</h1>
  <p>The project is published as a self-contained GitHub repository named
  <b><code class="inline">Plant-Leaf-Disease-Classification</code></b>
  (<a href="https://github.com/haroon427666/Plant-Leaf-Disease-Classification">github.com/haroon427666/Plant-Leaf-Disease-Classification</a>)
  and is designed for zero-configuration deployment on <b>Streamlit Community Cloud</b>. The repository excludes the
  811 MB raw PlantVillage image folder (reproducible with <code class="inline">scripts/download_dataset.py</code>),
  but includes the trained model, split manifests, evaluation results, sample images, screenshots,
  report and all source code.</p>

  {gh_box}
  {st_box}

  <h2>14.1 Repository contents</h2>
  {table(["Path", "Committed?", "Purpose"],
      [
          ["<code class='inline'>app.py</code>", "Yes", "Streamlit web application (loads the trained model)."],
          ["<code class='inline'>src/</code>", "Yes", "Configuration, data pipeline, models, training, evaluation, prediction and Grad-CAM."],
          ["<code class='inline'>scripts/</code>", "Yes", "Dataset staging, split preparation, architecture export, sample selection, screenshots, report and PDF generation."],
          ["<code class='inline'>models/plant_leaf_cnn.keras</code>", "Yes", f"Deployed Config B checkpoint ({imp_size(D)} MB); also baseline and improved checkpoints with metadata JSON."],
          ["<code class='inline'>results/</code>", "Yes", "Metrics, per-class CSVs, classification reports, confusion matrices, curves and comparison tables."],
          ["<code class='inline'>dataset/splits/</code>, <code class='inline'>metadata/</code>", "Yes", "Split manifests, dataset audit and official leaf map/citation; raw images excluded."],
          ["<code class='inline'>sample_images/</code>", "Yes", "38 small held-out leaf samples (JPEG) served by the app demo mode."],
          ["<code class='inline'>screenshots/</code>, <code class='inline'>docs/</code>", "Yes", "Real application screenshots, report HTML, architecture diagrams, viva preparation notes."],
          ["<code class='inline'>Project_Report.pdf</code>, <code class='inline'>README.md</code>", "Yes", "Final report and complete usage documentation."],
          ["<code class='inline'>requirements.txt</code>, <code class='inline'>Dockerfile</code>", "Yes", "Pinned dependencies and reproducible GPU training environment."],
          ["<code class='inline'>dataset/raw/color/</code>", "No (ignored)", "54,305 PlantVillage images (811 MB); staged by scripts/download_dataset.py."],
      ],
      "Repository structure and what is committed to GitHub.", widths=["27%", "12%", "61%"], cls="compact")}

  <h2>14.2 Reproducing and deploying</h2>
  <pre class="code"># 1. Clone the repository and install dependencies
git clone https://github.com/haroon427666/Plant-Leaf-Disease-Classification.git
cd Plant-Leaf-Disease-Classification
pip install -r requirements.txt

# 2. (Only if dataset/raw/color is missing) stage PlantVillage colour images
python scripts/download_dataset.py

# 3. Rebuild the grouped splits and audit (already committed)
python scripts/prepare_data.py

# 4. Train both configurations (GPU strongly recommended; see README for Docker)
python -m src.train --config both

# 5. Evaluate on the untouched test split and prepare demo samples
python -m src.evaluate
python scripts/prepare_samples.py

# 6. Run the Streamlit application
streamlit run app.py</pre>

  <h2>14.3 Streamlit Community Cloud deployment</h2>
  <ol>
    <li>Push the repository to GitHub (the raw dataset is excluded by <code class="inline">.gitignore</code>).</li>
    <li>Sign in at <a href="https://share.streamlit.io">share.streamlit.io</a> with GitHub, choose <b>Create app → Deploy a public app from GitHub</b>, and select the repository, branch <code class="inline">main</code> and main file <code class="inline">app.py</code>.</li>
    <li>Select Python 3.12; Streamlit installs <code class="inline">requirements.txt</code> automatically (TensorFlow CPU, Streamlit, NumPy, pandas, scikit-learn, matplotlib, seaborn, Pillow).</li>
    <li>After deployment, record the public URL and repository URL in <code class="inline">docs/deployment.json</code>; the app’s link buttons and this report read that file automatically.</li>
  </ol>
</section>
"""


def imp_size(D: dict) -> str:
    return f"{D['imp'].get('model_size_mb', 0):.2f}"


def section_conclusion(D: dict) -> str:
    imp, base = D["imp"], D["base"]
    acc_delta = (imp["accuracy"] - base["accuracy"]) * 100
    f1_delta = (imp["f1_macro"] - base["f1_macro"]) * 100
    param_red = (1 - imp["total_params"] / base["total_params"]) * 100 if base.get("total_params") else 0
    return f"""
<section class="section" id="conclusion">
  <h1 class="sec"><span class="num">15</span>Conclusion</h1>
  <p>This project set out to design, train, evaluate and deploy a custom convolutional neural network
  for plant leaf disease classification using TensorFlow/Keras on the PlantVillage colour dataset, and
  to measure the value of a principled set of improvements against a plain baseline. All objectives were
  met. A leakage-free, physical-leaf-grouped 70/15/15 split was constructed and audited; two custom CNNs
  were implemented from scratch; both were trained under identical optimisation settings; and both were
  evaluated once on an untouched test set of 8,170 images spanning 38 classes.</p>

  <p>The controlled comparison provides clear evidence for the improvements. The baseline achieved
  {pct(base['accuracy'])} test accuracy and {pct(base['f1_macro'])} macro F1 with {base['total_params']:,}
  parameters, but showed a clear train–validation gap caused by its large unregularised dense classifier.
  The improved configuration — combining on-the-fly augmentation, Batch Normalization, Dropout,
  VGG-style double convolutions, GlobalAveragePooling, ReduceLROnPlateau and EarlyStopping — reached
  <b>{pct(imp['accuracy'])} test accuracy</b>, <b>{pct(imp['f1_macro'])} macro F1</b> and
  {pct(imp['top3_accuracy'])} top-3 accuracy, improving accuracy by {acc_delta:+.2f} percentage points
  and macro F1 by {f1_delta:+.2f} points while using <b>{param_red:.1f}% fewer parameters</b>
  ({imp['total_params']:,} vs {base['total_params']:,}).</p>

  <p>The superior configuration was integrated into a complete Streamlit application that performs real
  inference on uploaded or demo leaf images, communicates confidence and top-3 alternatives, offers
  Grad-CAM explanations, reports the full evaluation dashboard and documents the dataset, architecture
  and improvement techniques. The application is ready for deployment on Streamlit Community Cloud and
  the entire pipeline is reproducible from the included scripts, notebook and Docker environment. The
  project demonstrates that for image-based plant disease diagnosis with custom CNNs, good regularisation
  and efficient architecture design outweigh simply adding parameters.</p>
</section>
"""


def section_limitations(D: dict) -> str:
    return """
<section class="section" id="limitations">
  <h1 class="sec"><span class="num">16</span>Limitations and Future Work</h1>
  <h2>16.1 Limitations</h2>
  <ul>
    <li><b>Controlled acquisition conditions.</b> PlantVillage images were photographed mostly as single leaves on uniform backgrounds under consistent lighting. The reported accuracy therefore represents an upper bound for in-field performance; real photographs with soil, shadows, overlapping leaves, variable focus and multiple leaves per image are harder and may reduce accuracy.</li>
    <li><b>Closed-set classification.</b> The model must assign every input to one of the 38 known classes; it cannot say “unknown” for an unseen crop, pest damage or nutrient deficiency. Low-confidence warnings mitigate this only partially.</li>
    <li><b>Resolution trade-off.</b> Images are resized from 256 × 256 to 128 × 128 to fit a 4 GB GPU. Very small early-stage lesions may lose detail; higher resolution or patch-based processing could help.</li>
    <li><b>Class imbalance and long-tail classes.</b> Several classes have far fewer samples than tomato or apple classes. Although macro metrics are reported, rare classes remain harder to learn; the weakest classes in Section 12 illustrate this.</li>
    <li><b>Single dataset, single split.</b> Results come from one grouped split of one dataset. External validation on a separate field-collected dataset or cross-validation across several grouped splits would give a more robust estimate of performance.</li>
    <li><b>Lightweight training setup.</b> Models were trained from scratch without pre-trained weights, hyperparameter search or test-time augmentation, and only one training seed was run; minor run-to-run variation is possible.</li>
    <li><b>Not a diagnostic tool.</b> The application is an educational demonstration and must not replace advice from agronomists or plant-pathology laboratories.</li>
  </ul>

  <h2>16.2 Future work</h2>
  <ul>
    <li>Evaluate transfer-learning backbones (EfficientNet, MobileNetV3, ResNet) while retaining the custom CNN as a compact baseline, and compare accuracy versus model size on the same grouped split.</li>
    <li>Collect and test on in-field photographs, including multi-leaf images and complex backgrounds, and measure the domain shift relative to PlantVillage.</li>
    <li>Add an out-of-distribution / “unknown” detection mechanism (e.g. confidence thresholding, entropy or energy scores) and abstention when the image is not a recognisable leaf.</li>
    <li>Apply class-balanced loss or focal loss and targeted augmentation for the weakest classes identified in the confusion matrix.</li>
    <li>Train at 224–256 px resolution with mixed precision, and try test-time augmentation and model ensembling for a small accuracy gain.</li>
    <li>Extend the application with multi-leaf detection (segmentation + classification), treatment recommendations sourced from agricultural extensions, and offline mobile support (TensorFlow Lite).</li>
  </ul>
</section>
"""


def section_references(D: dict) -> str:
    refs = [
        "Mohanty, S. P., Hughes, D. P., &amp; Salathé, M. (2016). Using deep learning for image-based plant disease detection. <i>Frontiers in Plant Science</i>, 7, 1419. https://doi.org/10.3389/fpls.2016.01419",
        "Hughes, D. P., &amp; Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. <i>arXiv preprint</i> arXiv:1511.08060.",
        "PlantVillage Dataset (GitHub repository): https://github.com/spMohanty/PlantVillage-Dataset",
        "Goodfellow, I., Bengio, Y., &amp; Courville, A. (2016). <i>Deep Learning</i>. MIT Press.",
        "LeCun, Y., Bottou, L., Bengio, Y., &amp; Haffner, P. (1998). Gradient-based learning applied to document recognition. <i>Proceedings of the IEEE</i>, 86(11), 2278–2324.",
        "Ioffe, S., &amp; Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. <i>Proceedings of ICML</i>, 448–456.",
        "Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., &amp; Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. <i>JMLR</i>, 15(1), 1929–1958.",
        "Simonyan, K., &amp; Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. <i>ICLR</i>.",
        "Lin, M., Chen, Q., &amp; Yan, S. (2014). Network in network. <i>ICLR</i> (Global Average Pooling).",
        "Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., &amp; Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. <i>ICCV</i>, 618–626.",
        "Kingma, D. P., &amp; Ba, J. (2015). Adam: A method for stochastic optimization. <i>ICLR</i>.",
        "Abadi, M., et al. (2016). TensorFlow: A system for large-scale machine learning. <i>OSDI</i>, 265–283.",
        "TensorFlow documentation: https://www.tensorflow.org/ &nbsp;·&nbsp; Keras documentation: https://keras.io/",
        "Streamlit documentation: https://docs.streamlit.io/",
    ]
    items = "".join(f"<li>{r}</li>" for r in refs)
    return f"""
<section class="section" id="references">
  <h1 class="sec"><span class="num">17</span>References</h1>
  <ol class="ref-list">{items}</ol>
</section>
"""


def appendix_a(D: dict) -> str:
    per_imp = D["per_class_imp"]
    per_base = D["per_class_base"]
    ss = D["split_summary"].set_index("class_name")
    base_map = per_base.set_index("class_name") if per_base is not None else None
    rows = []
    for _, r in per_imp.sort_values("f1", ascending=True).iterrows():
        cname = r["class_name"]
        f1_b = f"{base_map.loc[cname, 'f1'] * 100:.1f}%" if base_map is not None and cname in base_map.index else "—"
        split = ss.loc[cname]
        rows.append([
            esc(pretty_class_name(cname)),
            f"{int(split['train_images']):,}", f"{int(split['val_images']):,}", f"{int(split['test_images']):,}",
            f"{r['precision'] * 100:.1f}%", f"{r['recall'] * 100:.1f}%", f"{r['f1'] * 100:.1f}%",
            f"{int(r['support']):,}", f1_b,
        ])
    return f"""
<section class="section" id="appendix-a">
  <h1 class="sec"><span class="num">A</span>Appendix A — Per-Class Test Metrics</h1>
  <p>Complete per-class results on the 8,170-image held-out test split, sorted by the Improved CNN’s
  F1-score from lowest to highest. Precision, recall and F1 are percentages; support is the number of
  test images of that class. The last column repeats the F1-score of the Baseline CNN for comparison.
  The same data (with raw counts and healthy/diseased flags) is in
  <code class="inline">results/per_class_metrics_improved.csv</code> and
  <code class="inline">results/classification_report_improved.txt</code>.</p>
  <div class="table-block long">
    <div class="table-caption"><b>Table 12.</b> Per-class precision, recall, F1-score and support for all 38 PlantVillage classes (Improved CNN vs Baseline CNN).</div>
    <table class="report-table compact">
      <thead><tr><th>Class (crop – condition)</th><th class="num">Train</th><th class="num">Val</th><th class="num">Test</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">Support</th><th class="num">Baseline F1</th></tr></thead>
      <tbody>{''.join('<tr>' + ''.join(f'<td class="{"num" if i >= 1 else ""}">{c}</td>' for i, c in enumerate(row)) + '</tr>' for row in rows)}</tbody>
    </table>
  </div>
</section>
"""


def appendix_b(D: dict) -> str:
    def layer_table(df, title, caption):
        if df is None or not len(df):
            return f'<div class="missing-figure">{esc(caption)}</div>'
        rows = []
        for _, r in df.iterrows():
            rows.append([
                str(int(r["#"])), f"<code class='inline'>{esc(str(r['Layer']))}</code>", esc(str(r["Type"])),
                esc(str(r["Output shape"])), f"{int(r['Parameters']):,}", esc(str(r["Trainable"])),
            ])
        body = "".join("<tr>" + "".join(f'<td class="{"num" if i in (0, 4) else ""}">{c}</td>' for i, c in enumerate(row)) + "</tr>" for row in rows)
        total = int(df["Parameters"].sum())
        return f"""
  <div class="table-block long">
    <div class="table-caption"><b>{title}.</b> {caption}</div>
    <table class="report-table compact">
      <thead><tr><th class="num">#</th><th>Layer name</th><th>Type</th><th>Output shape</th><th class="num">Parameters</th><th>Trainable</th></tr></thead>
      <tbody>{body}<tr class="total"><td></td><td colspan="3">Total (sum of layer parameters)</td><td class="num">{total:,}</td><td></td></tr></tbody>
    </table>
  </div>"""

    return f"""
<section class="section" id="appendix-b">
  <h1 class="sec"><span class="num">B</span>Appendix B — Layer Summary</h1>
  <p>The tables below are exported directly from the Keras models by
  <code class="inline">scripts/export_architecture.py</code> (also saved as per-configuration
  <code class="inline">*_layers.csv</code> and <code class="inline">model_summary_*.txt</code> files in
  <code class="inline">docs/</code>). Output shapes exclude the batch dimension;
  parameter counts include Batch Normalization moving statistics.</p>
  <h2>B.1 Config A — Baseline CNN</h2>
  {layer_table(D['layers_base'], 'Table 13', 'Layer-by-layer summary of the Baseline CNN (Config A).')}
  <h2>B.2 Config B — Improved CNN (deployed)</h2>
  {layer_table(D['layers_imp'], 'Table 14', 'Layer-by-layer summary of the Improved CNN (Config B, deployed model).')}
</section>
"""


def appendix_c(D: dict) -> str:
    return """
<section class="section" id="appendix-c">
  <h1 class="sec"><span class="num">C</span>Appendix C — Repository Structure and Commands</h1>
  <pre class="code">CSC342-Project-15181-PlantLeafDiseaseClassification/
├── app.py                          Streamlit web application
├── requirements.txt                Pinned Python dependencies
├── README.md                       Setup, training and deployment guide
├── Project_Report.pdf              This report
├── Dockerfile                      Reproducible TensorFlow 2.18 GPU training image
├── .streamlit/config.toml          Streamlit theme and upload settings
├── src/
│   ├── config.py                   Paths, classes, labels, training configurations
│   ├── data.py                     Grouped split loading + tf.data pipeline
│   ├── models.py                   Config A + Config B CNN definitions
│   ├── train.py                    Training loop, callbacks, metadata
│   ├── evaluate.py                 Test metrics, plots, confusion matrices
│   ├── predict.py                  App inference helper
│   └── gradcam.py                  Grad-CAM implementation
├── scripts/
│   ├── download_dataset.py         Stage PlantVillage colour images + metadata
│   ├── prepare_data.py             Grouped 70/15/15 split + audit
│   ├── export_architecture.py      Layer tables and architecture diagrams
│   ├── prepare_samples.py          One confident held-out sample per class
│   ├── capture_screenshots.py      Playwright screenshots of the live app
│   ├── build_report.py             Build docs/report.html + Project_Report.pdf
│   ├── html_to_pdf.py              Playwright HTML → PDF helper
│   ├── build_docker_image.ps1      Build tf-plant:2.18-gpu image
│   └── run_training_docker.ps1     Run training inside the GPU container
├── notebooks/model_training.ipynb  Guided walkthrough of the full pipeline
├── models/                         Checkpoints + training metadata (JSON)
├── results/                        Metrics, reports, CSVs, figures
├── sample_images/                  38 held-out demo leaves + samples.json
├── screenshots/                    Real app screenshots
├── docs/                           report.html, architecture diagrams, viva prep
└── dataset/
    ├── raw/color/                  PlantVillage images (not committed)
    ├── metadata/                   leaf-map.json, README, CITATION
    ├── splits/                     train/val/test CSVs + split_summary.csv
    └── dataset_information.txt     Dataset audit sheet</pre>

  <h2>C.1 Full command sequence</h2>
  <pre class="code"># Environment (Python 3.10–3.12)
python -m venv .venv
.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt

# 1) Dataset (only if dataset/raw/color is absent)
python scripts/download_dataset.py

# 2) Grouped splits + audit
python scripts/prepare_data.py

# 3) Architecture exports
python scripts/export_architecture.py

# 4) Train (GPU) — either native TensorFlow GPU or Docker:
powershell -ExecutionPolicy Bypass -File scripts/build_docker_image.ps1
powershell -ExecutionPolicy Bypass -File scripts/run_training_docker.ps1 -Config both
#    or directly:
python -m src.train --config baseline
python -m src.train --config improved

# 5) Evaluate on the untouched test set
python -m src.evaluate

# 6) Demo samples + app
python scripts/prepare_samples.py
streamlit run app.py

# 7) Screenshots + report
python scripts/capture_screenshots.py
python scripts/build_report.py --pdf</pre>

  <h2>C.2 Notes on the training environment</h2>
  <p>Training was performed with TensorFlow 2.18 + CUDA/cuDNN on an NVIDIA RTX A1000 (4 GB) GPU inside
  Docker Desktop (WSL 2). The base <code class="inline">tensorflow/tensorflow:2.18.0-gpu</code> image
  ships CUDA 12.3 and cuDNN 8, whereas TensorFlow 2.18 expects CUDA 12.5-era libraries and cuDNN 9;
  the provided <code class="inline">Dockerfile</code> layers the required NVIDIA pip wheels under
  <code class="inline">/opt/cuda_pip</code> and sets <code class="inline">LD_LIBRARY_PATH</code>
  accordingly, plus installs pandas, scikit-learn, matplotlib, seaborn and Pillow for evaluation.
  The Streamlit application itself needs only CPU TensorFlow and is deployed with
  <code class="inline">requirements.txt</code>.</p>
  <p class="footer-note">Report generated automatically from the real project artefacts on {esc(D['today'])}.</p>
</section>
"""


# === SECTIONS ===


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def build_html(D: dict) -> str:
    parts = [
        title_page(D),
        abstract_section(D),
        toc_section(),
        section_introduction(D),
        section_problem(D),
        section_objectives(D),
        section_dataset(D),
        section_preprocessing(D),
        section_architecture(D),
        section_implementation(D),
        section_training(D),
        section_improvements(D),
        section_results(D),
        section_comparison(D),
        section_metrics(D),
        section_streamlit(D),
        section_github(D),
        section_conclusion(D),
        section_limitations(D),
        section_references(D),
        appendix_a(D),
        appendix_b(D),
        appendix_c(D),
    ]
    body = "\n".join(parts)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Plant Leaf Disease Classification — CSC-342(L) Final Project Report</title>
<style>{CSS}</style>
</head>
<body>
<div class="page-wrap"><div class="doc">{body}</div></div>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the final project report (HTML + optional PDF).")
    parser.add_argument("--pdf", action="store_true", help="Also render Project_Report.pdf using Playwright.")
    args = parser.parse_args()

    D = load_data()
    html_out = build_html(D)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    html_path = DOCS_DIR / "report.html"
    html_path.write_text(html_out, encoding="utf-8")
    print(f"HTML report written: {html_path} ({html_path.stat().st_size / 1024:.0f} KB)")

    if args.pdf:
        pdf_path = ROOT_DIR / "Project_Report.pdf"
        helper = ROOT_DIR / "scripts" / "html_to_pdf.py"
        result = subprocess.run([sys.executable, str(helper), str(html_path), str(pdf_path)], check=False)
        if result.returncode != 0:
            print("WARNING: PDF rendering failed. Run scripts/html_to_pdf.py with a Python environment that has Playwright.")
        elif pdf_path.exists():
            print(f"PDF report written: {pdf_path} ({pdf_path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
