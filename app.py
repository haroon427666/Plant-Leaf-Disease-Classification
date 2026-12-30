"""PlantLeaf AI - Streamlit application for Plant Leaf Disease Classification.

CSC-342(L) Artificial Neural Networks and Deep Learning - Final Term Project
Project CNN-01 | Student: Haroon Ajmal Khan Afridi (Registration No. 15181)

Run locally:
    streamlit run app.py

The app loads the actual trained Keras model (models/plant_leaf_cnn.keras) and
generates every prediction dynamically from the uploaded image.
"""

from __future__ import annotations

import html
import io
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from tensorflow import keras

from src.config import (
    CLASS_NAMES,
    DATASET_DIR,
    DEPLOY_MODEL_NAME,
    DOCS_DIR,
    IMG_SHAPE,
    IMG_SIZE,
    MODELS_DIR,
    NUM_CLASSES,
    RESULTS_DIR,
    ROOT_DIR,
    SAMPLE_IMAGES_DIR,
    SCREENSHOTS_DIR,
    TRAIN_CONFIGS,
    condition_name,
    crop_name,
    is_healthy,
    pretty_class_name,
)
from src.gradcam import make_gradcam_heatmap, overlay_gradcam
from src.models import get_last_conv_layer_name
from src.predict import predict_probabilities, top_k_predictions

# ---------------------------------------------------------------------------
# Page configuration, links and loader helpers
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PlantLeaf AI | Plant Leaf Disease Classification",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

MAX_UPLOAD_MB = 15
MIN_IMAGE_SIDE = 32
MAX_IMAGE_SIDE = 8000
SAMPLE_CLASSES_ORDER = ["Tomato___Early_blight", "Apple___Apple_scab", "Potato___Late_blight", "Grape___Black_rot", "Tomato___healthy"]

# Link configuration. Update after publishing the repository and deploying the app.
# Values can also be supplied through environment variables on Streamlit Cloud.
GITHUB_REPO_URL = os.environ.get("GITHUB_REPO_URL", "").strip()
LIVE_APP_URL = os.environ.get("LIVE_APP_URL", "").strip()
DEPLOYMENT_FILE = ROOT_DIR / "docs" / "deployment.json"
if DEPLOYMENT_FILE.exists():
    try:
        _dep = json.loads(DEPLOYMENT_FILE.read_text(encoding="utf-8"))
        GITHUB_REPO_URL = GITHUB_REPO_URL or str(_dep.get("github_url", "")).strip()
        LIVE_APP_URL = LIVE_APP_URL or str(_dep.get("streamlit_url", "")).strip()
    except Exception:
        pass


@st.cache_resource(show_spinner="Loading the trained CNN model...")
def load_model() -> keras.Model:
    model_path = MODELS_DIR / DEPLOY_MODEL_NAME
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    return keras.models.load_model(model_path, compile=False)


@st.cache_data(show_spinner=False)
def load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_samples() -> list[dict]:
    path = SAMPLE_IMAGES_DIR / "samples.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def read_text_if_exists(path: Path, default: str = "") -> str:
    return path.read_text(encoding="utf-8") if path.exists() else default


# ---------------------------------------------------------------------------
# Global styling
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
:root {
    --green-900: #0f2e1d;
    --green-800: #174a2c;
    --green-700: #1b5e20;
    --green-600: #2e7d32;
    --green-500: #43a047;
    --green-100: #e8f5e9;
    --sage-bg: #f4f8f1;
    --ink: #17251b;
    --muted: #5c6f62;
    --line: #dfe8df;
    --warm: #d84315;
    --warm-soft: #fff3e0;
    --amber: #b26a00;
}
html, body, [class*="css"] { font-family: 'Segoe UI', 'Inter', 'Helvetica Neue', Arial, sans-serif; }
.stApp { background: radial-gradient(1200px 500px at 15% -10%, #e7f3e4 0%, rgba(244,248,241,0) 60%), var(--sage-bg); }
.block-container { padding-top: 1.15rem; padding-bottom: 2.4rem; max-width: 1300px; }
header[data-testid="stHeader"] { background: transparent; height: 0; }
div[data-testid="stToolbar"], [data-testid="stToolbarActions"] { display: none !important; }
#MainMenu, footer { visibility: hidden; }

/* Sidebar */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #f1f7ee 0%, #e8f1e5 100%); border-right: 1px solid #d8e4d5; }
section[data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
.side-brand { display:flex; align-items:center; gap:.7rem; margin-bottom:.9rem; }
.side-logo { width:44px; height:44px; border-radius:14px; background:linear-gradient(145deg,#2e7d32,#1b5e20); display:flex; align-items:center; justify-content:center; font-size:23px; box-shadow:0 8px 18px rgba(27,94,32,.25); }
.side-brand b { font-size:1.18rem; color:var(--green-900); display:block; line-height:1.15; letter-spacing:-.02em; }
.side-brand span { font-size:.76rem; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; }
.side-card { background:#fff; border:1px solid var(--line); border-radius:16px; padding:.95rem 1rem; margin:.55rem 0 1rem 0; box-shadow:0 4px 14px rgba(20,50,30,.05); }
.side-card .label { font-size:.7rem; text-transform:uppercase; letter-spacing:.09em; color:var(--muted); font-weight:700; }
.side-card .value { font-size:1.02rem; font-weight:700; color:var(--green-900); margin:.15rem 0 .45rem 0; }
.side-metric { display:flex; justify-content:space-between; align-items:baseline; padding:.32rem 0; border-top:1px dashed #e3ebe1; font-size:.86rem; color:#34463a; }
.side-metric b { color:var(--green-700); font-size:.96rem; }
.side-fact { display:flex; gap:.55rem; align-items:flex-start; font-size:.83rem; color:#34463a; margin:.45rem 0; line-height:1.35; }
.side-fact .ico { width:1.15rem; text-align:center; }
.side-foot { margin-top:1.1rem; font-size:.72rem; color:#7b8b7e; line-height:1.45; border-top:1px solid #d8e4d5; padding-top:.75rem; }

/* Hero */
.hero { position:relative; overflow:hidden; border-radius:24px; padding:2.05rem 2.3rem 1.85rem 2.3rem; color:#fff;
    background: linear-gradient(118deg, #0d2c1b 0%, #164a2b 38%, #1f6a33 72%, #2f8b3f 100%);
    box-shadow: 0 18px 42px rgba(15, 46, 29, .26); margin-bottom: 1.05rem; }
.hero::after { content:""; position:absolute; width:330px; height:330px; border-radius:50%; right:-90px; top:-130px;
    background: radial-gradient(circle at 35% 35%, rgba(163,224,140,.38), rgba(163,224,140,.06) 62%, transparent 70%); }
.hero::before { content:""; position:absolute; width:190px; height:190px; border-radius:50%; right:120px; bottom:-120px;
    background: radial-gradient(circle, rgba(255,255,255,.12), transparent 68%); }
.hero-inner { position:relative; z-index:2; max-width: 880px; }
.hero-pill { display:inline-flex; align-items:center; gap:.4rem; font-size:.73rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase;
    background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.22); padding:.34rem .75rem; border-radius:999px; color:#dff3d8; margin-bottom:.85rem; }
.hero h1 { font-size:2.35rem; line-height:1.12; margin:0 0 .55rem 0; font-weight:800; letter-spacing:-.03em; color:#fff; }
.hero p.lead { font-size:1.02rem; line-height:1.55; color:#dbefd8; margin:0 0 1.05rem 0; max-width:760px; }
.hero-badges { display:flex; flex-wrap:wrap; gap:.5rem; margin-bottom:1.05rem; }
.hero-badge { background:rgba(255,255,255,.11); border:1px solid rgba(255,255,255,.18); color:#f3fbf0; font-size:.8rem; padding:.36rem .72rem; border-radius:999px; font-weight:600; }
.hero-badge b { color:#c8f0b8; }
.hero-meta { display:flex; flex-wrap:wrap; gap:.35rem 1.4rem; font-size:.8rem; color:#bcd9b9; border-top:1px solid rgba(255,255,255,.14); padding-top:.8rem; }
.hero-meta b { color:#f1faee; font-weight:600; }
.hero-leaf { position:absolute; right:2.1rem; top:50%; transform:translateY(-50%); width:138px; height:138px; border-radius:50%;
    background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.16); display:flex; align-items:center; justify-content:center; font-size:70px; z-index:1;
    box-shadow: inset 0 0 40px rgba(255,255,255,.08); }

/* Tabs */
button[data-baseweb="tab"] { font-weight:700 !important; font-size:.95rem !important; color:#516558 !important; padding-top:.55rem !important; padding-bottom:.55rem !important; }
button[data-baseweb="tab"][aria-selected="true"] { color:var(--green-700) !important; }
div[data-baseweb="tab-highlight"] { background-color: var(--green-600) !important; height:3px !important; border-radius:3px; }
div[data-baseweb="tab-border"] { background-color:#dbe6d9 !important; }

/* Cards & headings */
.section-kicker { font-size:.72rem; text-transform:uppercase; letter-spacing:.12em; font-weight:800; color:var(--green-600); margin-bottom:.2rem; }
.section-title { font-size:1.32rem; font-weight:800; color:var(--green-900); letter-spacing:-.02em; margin:0 0 .2rem 0; }
.section-sub { color:var(--muted); font-size:.9rem; margin:0 0 .85rem 0; line-height:1.45; }
div[data-testid="stVerticalBlockBorderWrapper"] { background: rgba(255,255,255,.92); border:1px solid var(--line) !important; border-radius:18px !important; box-shadow:0 8px 24px rgba(20,50,30,.05); }
div[data-testid="stVerticalBlockBorderWrapper"] > div { padding: .25rem .3rem; }

.stat-grid { display:grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap:.8rem; margin:.2rem 0 1rem 0; }
.stat-grid.five { grid-template-columns: repeat(5, minmax(0, 1fr)); }
.stat-card { background:#fff; border:1px solid var(--line); border-radius:16px; padding:.85rem 1rem .8rem 1rem; box-shadow:0 6px 18px rgba(20,50,30,.045); }
.stat-label { font-size:.68rem; text-transform:uppercase; letter-spacing:.09em; font-weight:800; color:#6a7d6e; }
.stat-value { font-size:1.55rem; font-weight:800; color:var(--green-800); letter-spacing:-.03em; line-height:1.25; margin-top:.18rem; }
.stat-sub { font-size:.75rem; color:var(--muted); margin-top:.12rem; }
.stat-sub .up { color:#1b7a34; font-weight:700; }

/* Prediction */
.pred-card { border-radius:20px; padding:1.35rem 1.45rem; background:#fff; border:1px solid var(--line); box-shadow:0 10px 28px rgba(20,50,30,.07); position:relative; overflow:hidden; }
.pred-card::before { content:""; position:absolute; left:0; top:0; bottom:0; width:7px; background:var(--accent, #2e7d32); }
.pred-top { display:flex; justify-content:space-between; gap:1rem; align-items:flex-start; }
.badge { display:inline-flex; align-items:center; gap:.35rem; font-size:.72rem; font-weight:800; letter-spacing:.08em; text-transform:uppercase; padding:.32rem .68rem; border-radius:999px; margin-bottom:.55rem; }
.badge.healthy { background:#e6f4e8; color:#1b5e20; border:1px solid #b9dfc0; }
.badge.diseased { background:#fff0e8; color:#b53a12; border:1px solid #f5c6b1; }
.pred-crop { font-size:.9rem; font-weight:700; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; margin-bottom:.1rem; }
.pred-name { font-size:1.72rem; font-weight:800; color:var(--green-900); letter-spacing:-.025em; line-height:1.15; }
.pred-note { color:var(--muted); font-size:.83rem; margin-top:.35rem; line-height:1.45; }
.conf-ring { --p: 0; --ring: #2e7d32; width:104px; height:104px; min-width:104px; border-radius:50%; background:conic-gradient(var(--ring) calc(var(--p) * 1%), #e5ede4 0);
    display:flex; align-items:center; justify-content:center; box-shadow: inset 0 0 0 1px rgba(0,0,0,.02); }
.conf-inner { width:80px; height:80px; border-radius:50%; background:#fff; display:flex; flex-direction:column; align-items:center; justify-content:center; box-shadow:0 2px 10px rgba(0,0,0,.06); }
.conf-inner b { font-size:1.28rem; color:var(--green-900); letter-spacing:-.03em; line-height:1.05; }
.conf-inner span { font-size:.62rem; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; font-weight:700; }

.bars { margin-top:1.05rem; }
.bars-title { font-size:.78rem; text-transform:uppercase; letter-spacing:.09em; font-weight:800; color:#5c6f62; margin-bottom:.55rem; }
.bar-row { display:grid; grid-template-columns: 1.55fr 2fr 0.48fr; gap:.7rem; align-items:center; margin:.5rem 0; }
.bar-label { font-size:.84rem; font-weight:600; color:#25382b; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.bar-label .rank { color:#87978a; font-weight:700; margin-right:.28rem; }
.bar-track { height:9px; border-radius:999px; background:#e8efe7; overflow:hidden; }
.bar-fill { height:100%; border-radius:999px; background:linear-gradient(90deg,#43a047,#1b5e20); }
.bar-row.secondary .bar-fill { background:linear-gradient(90deg,#9ccc9f,#6aa86f); }
.bar-row.secondary .bar-label { color:#5c6f62; font-weight:500; }
.bar-pct { font-size:.84rem; font-weight:700; color:var(--green-800); text-align:right; font-variant-numeric: tabular-nums; }

.match-box { margin-top:.9rem; padding:.65rem .8rem; border-radius:12px; font-size:.83rem; font-weight:600; line-height:1.4; }
.match-box.ok { background:#edf7ee; color:#1b5e20; border:1px solid #c3e2c8; }
.match-box.bad { background:#fff4e5; color:#8a4b00; border:1px solid #f3d3a4; }

.placeholder { border:1.5px dashed #c4d6c3; border-radius:18px; padding:2.1rem 1.4rem; text-align:center; background:rgba(255,255,255,.6); color:var(--muted); }
.placeholder .big { font-size:2.3rem; margin-bottom:.3rem; }
.placeholder b { color:var(--green-900); font-size:1.02rem; display:block; margin-bottom:.3rem; }
.placeholder p { margin:0 auto; max-width:420px; font-size:.86rem; line-height:1.5; }

.steps { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:.8rem; margin-top:.25rem; }
.step-card { background:#fff; border:1px solid var(--line); border-radius:16px; padding:.9rem 1rem; box-shadow:0 5px 16px rgba(20,50,30,.04); }
.step-num { width:28px; height:28px; border-radius:9px; background:var(--green-100); color:var(--green-700); font-weight:800; font-size:.82rem; display:flex; align-items:center; justify-content:center; margin-bottom:.5rem; }
.step-card b { display:block; color:var(--green-900); font-size:.92rem; margin-bottom:.22rem; }
.step-card span { color:var(--muted); font-size:.8rem; line-height:1.45; display:block; }

.callout { display:flex; gap:.75rem; align-items:center; background:linear-gradient(100deg,#edf7eb,#f8fbf6); border:1px solid #d3e5d2; border-radius:15px; padding:.75rem .95rem; font-size:.85rem; color:#31463a; line-height:1.4; margin:.3rem 0 .2rem 0; }
.callout .ico { font-size:1.35rem; }
.callout b { color:var(--green-800); }

/* Tables */
.table-wrap { overflow-x:auto; border:1px solid var(--line); border-radius:14px; background:#fff; margin:.35rem 0 .7rem 0; }
table.data-table { width:100%; border-collapse:collapse; font-size:.84rem; color:#223428; }
table.data-table th { background:#f0f6ee; color:#405746; font-weight:800; font-size:.71rem; letter-spacing:.075em; text-transform:uppercase; padding:.62rem .75rem; text-align:left; border-bottom:1px solid var(--line); white-space:nowrap; }
table.data-table td { padding:.55rem .75rem; border-bottom:1px solid #edf2ec; vertical-align:middle; }
table.data-table tr:last-child td { border-bottom:none; }
table.data-table td.num, table.data-table th.num { text-align:right; font-variant-numeric: tabular-nums; }
table.data-table td.metric { font-weight:600; color:#2a4031; }
table.data-table tr.highlight td { background:#f7fbf5; }
.pill { display:inline-block; padding:.14rem .5rem; border-radius:999px; font-size:.69rem; font-weight:800; letter-spacing:.03em; }
.pill.win { background:#e6f4e8; color:#1b5e20; }
.pill.lose { background:#eef1ee; color:#65766a; }
.pill.info { background:#eef4fb; color:#28527a; }
.pos { color:#1b7a34; font-weight:700; }
.neg { color:#b53a12; font-weight:700; }
.muted { color:var(--muted); }
.small { font-size:.78rem; }

.arch-grid { display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:.8rem; }
.arch-card { background:#fff; border:1px solid var(--line); border-radius:16px; padding:1rem 1.05rem; }
.arch-card h4 { margin:0 0 .2rem 0; font-size:.98rem; color:var(--green-900); }
.arch-card .tag { font-size:.69rem; font-weight:800; text-transform:uppercase; letter-spacing:.08em; color:var(--green-600); }
.arch-card p { color:var(--muted); font-size:.82rem; line-height:1.5; margin:.35rem 0 .55rem 0; }
.chip-row { display:flex; flex-wrap:wrap; gap:.35rem; }
.chip { font-size:.73rem; font-weight:600; padding:.27rem .58rem; border-radius:8px; background:#f0f6ee; color:#34503b; border:1px solid #dce9da; }
.chip.alt { background:#fff4e8; border-color:#f4dcc2; color:#8a4b00; }

.clo-grid { display:grid; grid-template-columns: 58px 1fr 90px; gap:0; font-size:.84rem; }
.clo-grid > div { padding:.55rem .7rem; border-bottom:1px solid #edf2ec; }
.clo-grid .head { font-weight:800; font-size:.71rem; text-transform:uppercase; letter-spacing:.08em; color:#526756; background:#f0f6ee; }
.clo-grid .code { font-weight:800; color:var(--green-700); }

.footer { text-align:center; color:#758779; font-size:.76rem; line-height:1.6; padding:1.35rem 1rem .3rem 1rem; border-top:1px solid #dbe6d9; margin-top:1.5rem; }
.footer b { color:#405746; }

@media (max-width: 1100px) {
    .hero-leaf { display:none; }
    .stat-grid, .stat-grid.five { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .steps { grid-template-columns: 1fr; }
    .arch-grid { grid-template-columns: 1fr; }
}
@media (max-width: 720px) {
    .hero { padding: 1.45rem 1.2rem; }
    .hero h1 { font-size: 1.65rem; }
    .bar-row { grid-template-columns: 1.25fr 1.3fr .48fr; }
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Load artefacts (fail gracefully with actionable messages)
# ---------------------------------------------------------------------------
try:
    metrics_bundle = load_json(str(RESULTS_DIR / "metrics.json"))
    deploy_meta = load_json(str(MODELS_DIR / "deploy_metadata.json"))
    comparison_df = load_csv(str(RESULTS_DIR / "comparison_table.csv"))
    per_class_df = load_csv(str(RESULTS_DIR / "per_class_metrics_improved.csv"))
    top_confusions_df = load_csv(str(RESULTS_DIR / "top_confusions.csv"))
    split_summary = load_csv(str(DATASET_DIR / "splits" / "split_summary.csv"))
except Exception as exc:
    st.error(
        "Project artefacts could not be loaded. Make sure `models/`, `results/`, `dataset/splits/` "
        f"and the trained model are present in the repository. Details: {exc}"
    )
    st.stop()

IMPROVED = metrics_bundle["configs"]["improved"]
BASELINE = metrics_bundle["configs"].get("baseline", {})
SAMPLES = load_samples()
SAMPLES_BY_FILE = {s["file"]: s for s in SAMPLES}
SAMPLES_BY_CLASS = {s["class_name"]: s for s in SAMPLES}

try:
    model = load_model()
except Exception as exc:
    st.error(
        f"The trained model could not be loaded from `models/{DEPLOY_MODEL_NAME}`. "
        f"Please check the file or retrain with `python -m src.train --config both`. Details: {exc}"
    )
    st.stop()

LAST_CONV_LAYER = get_last_conv_layer_name(model)
_LAST_CONV_SHAPE = model.get_layer(LAST_CONV_LAYER).output.shape[1:3]
LAST_CONV_MAP_TEXT = " × ".join(str(int(dim)) for dim in _LAST_CONV_SHAPE if dim is not None)
INPUT_SHAPE_TEXT = f"{IMG_SHAPE[0]} × {IMG_SHAPE[1]} × {IMG_SHAPE[2]}"


def fmt_pct(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%"


def section_header(kicker: str, title: str, subtitle: str = "") -> None:
    sub = f'<p class="section-sub">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div>{sub}',
        unsafe_allow_html=True,
    )


def render_table(headers: list[str], rows: list[list[str]], numeric_cols: set[int] | None = None, highlight_rows: set[int] | None = None) -> str:
    numeric_cols = numeric_cols or set()
    highlight_rows = highlight_rows or set()
    th = "".join(f'<th class="{"num" if i in numeric_cols else ""}">{h}</th>' for i, h in enumerate(headers))
    body = []
    for r_idx, row in enumerate(rows):
        cls = ' class="highlight"' if r_idx in highlight_rows else ""
        tds = "".join(f'<td class="{"num" if c_idx in numeric_cols else ""}">{cell}</td>' for c_idx, cell in enumerate(row))
        body.append(f"<tr{cls}>{tds}</tr>")
    return f'<div class="table-wrap"><table class="data-table"><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
<div class="side-brand">
  <div class="side-logo">🌿</div>
  <div><b>PlantLeaf AI</b><span>CSC-342(L) Final Project</span></div>
</div>
<div class="side-card">
  <div class="label">Deployed model</div>
  <div class="value">Config B · Improved CNN</div>
  <div class="side-metric"><span>Test accuracy</span><b>{acc}</b></div>
  <div class="side-metric"><span>Macro F1-score</span><b>{f1}</b></div>
  <div class="side-metric"><span>Top-3 accuracy</span><b>{top3}</b></div>
  <div class="side-metric"><span>Parameters</span><b>{params}</b></div>
</div>
<div class="side-card">
  <div class="label">Project facts</div>
  <div class="side-fact"><span class="ico">🆔</span><span><b>CNN-01</b> · Plant Leaf Disease Classification</span></div>
  <div class="side-fact"><span class="ico">🎓</span><span>Haroon Ajmal Khan Afridi<br>Registration No. <b>15181</b></span></div>
  <div class="side-fact"><span class="ico">📚</span><span>CSC-342(L) Artificial Neural Networks &amp; Deep Learning</span></div>
  <div class="side-fact"><span class="ico">🧑‍🏫</span><span>Course Instructor: <b>Muhammad Salman</b></span></div>
  <div class="side-fact"><span class="ico">🧠</span><span>Framework: <b>TensorFlow / Keras</b></span></div>
</div>
<div class="side-foot">
  Built with a custom CNN trained from scratch on 54,305 PlantVillage leaf images.<br>
  Educational demonstration only — not a substitute for laboratory diagnosis.
</div>
""".format(
            acc=fmt_pct(IMPROVED["accuracy"]),
            f1=fmt_pct(IMPROVED["f1_macro"]),
            top3=fmt_pct(IMPROVED["top3_accuracy"]),
            params=f"{IMPROVED['total_params'] / 1e6:.2f}M",
        ),
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
  <div class="hero-leaf">🌿</div>
  <div class="hero-inner">
    <div class="hero-pill">🍃 CSC-342(L) · Final Term Project · CNN-01</div>
    <h1>Plant Leaf Disease Classification</h1>
    <p class="lead">A custom Convolutional Neural Network that inspects a leaf image and identifies its crop and health condition across
    <b>38 classes</b> — 26 diseases and 12 healthy states — to support early crop monitoring.</p>
    <div class="hero-badges">
      <span class="hero-badge">🧠 <b>Custom CNN</b> from scratch</span>
      <span class="hero-badge">🖼️ <b>54,305</b> PlantVillage images</span>
      <span class="hero-badge">🎯 <b>{acc}</b> test accuracy</span>
      <span class="hero-badge">🔍 Top-3 + Grad-CAM</span>
    </div>
    <div class="hero-meta">
      <span>Student: <b>Haroon Ajmal Khan Afridi</b> · Reg. No. <b>15181</b></span>
      <span>Instructor: <b>Muhammad Salman</b></span>
      <span>Department of Computer Science · City University of Science and Information Technology</span>
    </div>
  </div>
</div>
""".format(acc=fmt_pct(IMPROVED["accuracy"])),
    unsafe_allow_html=True,
)

ACTION1, ACTION2 = st.columns([1.7, 1])
with ACTION1:
    st.markdown(
        f'<div class="callout"><span class="ico">✅</span><span><b>Live model loaded:</b> Config B — Improved CNN '
        f'({IMPROVED["total_params"]:,} parameters) · evaluated on {IMPROVED["test_images"]:,} held-out test images · '
        f'macro F1 <b>{fmt_pct(IMPROVED["f1_macro"])}</b> · top-3 accuracy <b>{fmt_pct(IMPROVED["top3_accuracy"])}</b>.</span></div>',
        unsafe_allow_html=True,
    )
with ACTION2:
    if LIVE_APP_URL:
        st.link_button("🚀 Open live app", LIVE_APP_URL, use_container_width=True)
    elif GITHUB_REPO_URL:
        st.link_button("💻 View GitHub repository", GITHUB_REPO_URL, use_container_width=True)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_diagnose, tab_perf, tab_dataset, tab_about = st.tabs(
    ["🔬  Diagnose a Leaf", "📊  Model Performance", "🌿  Dataset & Model", "ℹ️  About & Links"]
)

# ===========================================================================
# TAB 1 — DIAGNOSE
# ===========================================================================
with tab_diagnose:
    section_header(
        "Live prediction",
        "Upload a leaf image and let the CNN inspect it",
        "Choose a file or try one of the held-out test samples. Every prediction is computed live by the trained Keras model.",
    )
    col_input, col_result = st.columns([0.95, 1.18], gap="large")

    uploaded_file = None
    sample_record = None
    image = None
    ground_truth = None
    source_note = ""

    with col_input:
        with st.container(border=True):
            st.markdown("#### 1 · Provide a leaf image")
            input_mode = st.radio(
                "Input method",
                ["Upload image", "Try a sample leaf"],
                horizontal=True,
                label_visibility="collapsed",
                key="input_mode",
            )

            if input_mode == "Upload image":
                uploaded_file = st.file_uploader(
                    "Upload a plant leaf image",
                    type=["jpg", "jpeg", "png", "webp", "bmp"],
                    help=f"JPG, PNG, WEBP or BMP · maximum {MAX_UPLOAD_MB} MB · at least {MIN_IMAGE_SIDE} × {MIN_IMAGE_SIDE} pixels.",
                    key="leaf_uploader",
                )
                if uploaded_file is not None:
                    file_size_mb = uploaded_file.size / (1024 * 1024)
                    if uploaded_file.size > MAX_UPLOAD_MB * 1024 * 1024:
                        st.error(f"This file is {file_size_mb:.1f} MB. Please upload an image smaller than {MAX_UPLOAD_MB} MB.")
                    else:
                        try:
                            candidate = Image.open(uploaded_file)
                            candidate.load()
                            if candidate.width < MIN_IMAGE_SIDE or candidate.height < MIN_IMAGE_SIDE:
                                st.error(
                                    f"Image is too small ({candidate.width} × {candidate.height} px). "
                                    f"Please upload an image of at least {MIN_IMAGE_SIDE} × {MIN_IMAGE_SIDE} pixels."
                                )
                            elif candidate.width > MAX_IMAGE_SIDE or candidate.height > MAX_IMAGE_SIDE:
                                st.error(
                                    f"Image is too large ({candidate.width} × {candidate.height} px). "
                                    f"Maximum supported side is {MAX_IMAGE_SIDE} pixels."
                                )
                            else:
                                image = candidate.convert("RGB")
                                source_note = f"Uploaded file · {html.escape(uploaded_file.name)} · {file_size_mb:.2f} MB"
                        except (UnidentifiedImageError, OSError, ValueError):
                            st.error(
                                "The uploaded file could not be read as an image. It may be corrupted or not a valid "
                                "JPG / PNG / WEBP / BMP file. Please try another image."
                            )
                else:
                    st.caption(f"JPG, PNG, WEBP or BMP · up to {MAX_UPLOAD_MB} MB · minimum {MIN_IMAGE_SIDE} × {MIN_IMAGE_SIDE} px")
            else:
                if not SAMPLES:
                    st.error("No demo samples are available. Please upload an image instead.")
                else:
                    sample_opts = [s["pretty_name"] for s in SAMPLES]
                    # Put a few interesting examples first for a friendly default.
                    default_idx = 0
                    for preferred in SAMPLE_CLASSES_ORDER:
                        match = next((i for i, s in enumerate(SAMPLES) if s["class_name"] == preferred), None)
                        if match is not None:
                            default_idx = match
                            break
                    choice = st.selectbox(
                        "Choose a sample leaf from the held-out test set",
                        options=range(len(SAMPLES)),
                        index=default_idx,
                        format_func=lambda i: (
                            f"{SAMPLES[i]['pretty_name']}  ·  {'healthy' if SAMPLES[i]['healthy'] else 'diseased'}"
                        ),
                        key="sample_picker",
                    )
                    sample_record = SAMPLES[int(choice)]
                    sample_path = SAMPLE_IMAGES_DIR / sample_record["file"]
                    if sample_path.exists():
                        try:
                            image = Image.open(sample_path).convert("RGB")
                            ground_truth = sample_record["class_name"]
                            source_note = f"Demo sample from held-out test set · source confidence {sample_record['test_confidence'] * 100:.1f}%"
                        except Exception:
                            st.error("The selected sample could not be loaded. Please choose another sample.")
                    else:
                        st.error("Sample image file is missing from the repository.")

            if image is not None:
                st.image(image, caption=source_note, use_container_width=True)
                info_cols = st.columns(3)
                info_cols[0].markdown(f"<div class='small muted'>Original size</div><b>{image.width} × {image.height} px</b>", unsafe_allow_html=True)
                info_cols[1].markdown(f"<div class='small muted'>Model input</div><b>{IMG_SIZE[0]} × {IMG_SIZE[1]} × 3</b>", unsafe_allow_html=True)
                info_cols[2].markdown("<div class='small muted'>Mode</div><b>RGB colour</b>", unsafe_allow_html=True)
            else:
                st.markdown(
                    """
<div class="placeholder">
  <div class="big">🍃</div>
  <b>No leaf image selected yet</b>
  <p>Upload a clear photo of a single leaf (or switch to <b>Try a sample leaf</b>) to see a live prediction from the CNN.</p>
</div>
""",
                    unsafe_allow_html=True,
                )

    with col_result:
        with st.container(border=True):
            st.markdown("#### 2 · CNN prediction")
            if image is None:
                st.markdown(
                    """
<div class="placeholder" style="margin-top:.35rem;">
  <div class="big">🔎</div>
  <b>Waiting for an image…</b>
  <p>The trained network will preprocess the leaf, run a forward pass and return the predicted class with its confidence,
  the top-3 alternatives and an optional Grad-CAM explanation.</p>
</div>
<div class="steps" style="margin-top:.9rem;">
  <div class="step-card"><div class="step-num">1</div><b>Preprocess</b><span>RGB conversion, resize to 128 × 128, rescale pixels to [0, 1] inside the model.</span></div>
  <div class="step-card"><div class="step-num">2</div><b>Classify</b><span>Custom CNN computes a probability for each of the 38 PlantVillage classes.</span></div>
  <div class="step-card"><div class="step-num">3</div><b>Explain</b><span>Top-3 probabilities, crop & condition name and optional Grad-CAM heatmap.</span></div>
</div>
""",
                    unsafe_allow_html=True,
                )
            else:
                try:
                    with st.spinner("Running the custom CNN on this leaf..."):
                        probs = predict_probabilities(model, image)
                        top5 = top_k_predictions(probs, k=5)
                    top1 = top5[0]
                    healthy_pred = bool(top1["healthy"])
                    accent = "#2e7d32" if healthy_pred else "#d84315"
                    ring_color = "#2e7d32" if healthy_pred else "#d84315"
                    badge_cls = "healthy" if healthy_pred else "diseased"
                    badge_txt = "🌿 Healthy leaf" if healthy_pred else "⚠️ Disease detected"
                    conf_pct = top1["confidence"] * 100

                    st.markdown(
                        f"""
<div class="pred-card" style="--accent:{accent};">
  <div class="pred-top">
    <div>
      <span class="badge {badge_cls}">{badge_txt}</span>
      <div class="pred-crop">Predicted crop · {html.escape(top1['crop'])}</div>
      <div class="pred-name">{html.escape(top1['condition'])}</div>
    </div>
    <div class="conf-ring" style="--p:{conf_pct:.1f}; --ring:{ring_color};">
      <div class="conf-inner"><b>{conf_pct:.1f}%</b><span>confidence</span></div>
    </div>
  </div>
  <div class="pred-note">
    The model classified this leaf as <b>{html.escape(top1['pretty_name'])}</b> from among {NUM_CLASSES} classes.
    Confidence is the softmax probability assigned to the top class.
  </div>
</div>
""",
                        unsafe_allow_html=True,
                    )

                    if ground_truth is not None:
                        gt_pretty = pretty_class_name(ground_truth)
                        if ground_truth == top1["class_name"]:
                            st.markdown(
                                f'<div class="match-box ok">✓ Matches the held-out ground-truth label: <b>{html.escape(gt_pretty)}</b> '
                                f'(test image not used during training).</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                f'<div class="match-box bad">Ground truth for this held-out sample is <b>{html.escape(gt_pretty)}</b>, '
                                f'so this prediction is incorrect. Errors like this are analysed in the report.</div>',
                                unsafe_allow_html=True,
                            )

                    if conf_pct < 60:
                        st.warning(
                            "Low confidence (below 60%). The leaf may be out of the training distribution, blurred, "
                            "or not a supported crop. Treat this prediction with caution and try a clearer image."
                        )
                    elif conf_pct < 85:
                        st.info("Moderate confidence. A clearer, well-lit photo of a single leaf usually gives a more decisive result.")

                    bars_html = ['<div class="bars"><div class="bars-title">Top-3 possibilities</div>']
                    for rank, item in enumerate(top5[:3], start=1):
                        cls_row = "" if rank == 1 else " secondary"
                        width = max(1.5, item["confidence"] * 100)
                        bars_html.append(
                            f'<div class="bar-row{cls_row}"><div class="bar-label"><span class="rank">#{rank}</span>'
                            f'{html.escape(item["pretty_name"])}</div>'
                            f'<div class="bar-track"><div class="bar-fill" style="width:{width:.1f}%;"></div></div>'
                            f'<div class="bar-pct">{item["confidence"] * 100:.1f}%</div></div>'
                        )
                    bars_html.append("</div>")
                    st.markdown("".join(bars_html), unsafe_allow_html=True)

                    with st.expander("Top-5 predictions (table)"):
                        top5_df = pd.DataFrame(
                            {
                                "Rank": [1, 2, 3, 4, 5],
                                "Crop": [t["crop"] for t in top5],
                                "Condition": [t["condition"] for t in top5],
                                "Status": ["Healthy" if t["healthy"] else "Diseased" for t in top5],
                                "Confidence (%)": [round(t["confidence"] * 100, 2) for t in top5],
                            }
                        )
                        st.dataframe(top5_df, hide_index=True, use_container_width=True)

                    with st.expander("Where did the model look? (Grad-CAM explanation)"):
                        st.caption(
                            f"Grad-CAM highlights the spatial regions that contributed most to the predicted class "
                            f"({top1['pretty_name']}). The last convolutional layer is `{LAST_CONV_LAYER}` ({LAST_CONV_MAP_TEXT} feature map)."
                        )
                        show_cam = st.checkbox("Generate Grad-CAM overlay for this prediction", value=False, key="show_cam")
                        if show_cam:
                            try:
                                from src.predict import preprocess_pil

                                arr = preprocess_pil(image)
                                heatmap = make_gradcam_heatmap(arr, model, last_conv_layer_name=LAST_CONV_LAYER, pred_index=top1["index"])
                                overlay = overlay_gradcam(image, heatmap)
                                cam_col1, cam_col2 = st.columns(2)
                                cam_col1.image(image, caption="Input leaf (resized for display)", use_container_width=True)
                                cam_col2.image(overlay, caption="Grad-CAM overlay (red = most influential regions)", use_container_width=True)
                            except Exception as exc:
                                st.warning(f"Grad-CAM could not be generated for this image: {exc}")
                        else:
                            st.caption("Tick the box above to compute the heatmap live (adds a fraction of a second).")

                    with st.expander("How should I read this result?"):
                        if healthy_pred:
                            st.markdown(
                                "- The network sees **no disease pattern** for the predicted crop.\n"
                                "- Continue routine monitoring: early symptoms can be subtle and are easier to manage before they spread.\n"
                                "- If a plant looks sick despite a *healthy* prediction, inspect the underside of leaves and consult an agronomist."
                            )
                        else:
                            st.markdown(
                                "- The network matched this leaf to a **disease class** learned from PlantVillage.\n"
                                "- The top-3 list shows plausible alternatives; the confidence ring shows how certain the model is.\n"
                                "- This is an **educational decision-support demo**, not a laboratory diagnosis. Confirm before applying treatment."
                            )
                    st.caption(
                        f"Prediction generated live by `models/{DEPLOY_MODEL_NAME}` · {IMPROVED['total_params']:,} parameters · "
                        f"input {INPUT_SHAPE_TEXT} · seed 42."
                    )
                except Exception as exc:
                    st.error(f"Prediction failed for this image. Please try another file. Details: {exc}")

    st.markdown("<div style='height:.65rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        """
<div class="steps">
  <div class="step-card"><div class="step-num">✓</div><b>Validated input</b><span>Only readable images ≥ 32 × 32 px and ≤ 15 MB are accepted; corrupt files and wrong file types are rejected with a clear message.</span></div>
  <div class="step-card"><div class="step-num">⚡</div><b>Real inference, no shortcuts</b><span>The uploaded array is resized to 128 × 128, passed through the saved Keras model and converted to probabilities with softmax.</span></div>
  <div class="step-card"><div class="step-num">🔬</div><b>Built-in transparency</b><span>Top-3 scores, low-confidence warnings and Grad-CAM help you judge when the prediction can be trusted.</span></div>
</div>
""",
        unsafe_allow_html=True,
    )

# ===========================================================================
# TAB 2 — PERFORMANCE
# ===========================================================================
with tab_perf:
    section_header(
        "Evaluation on the held-out test set",
        "Model performance & comparison",
        f"Config B (Improved CNN) is compared with Config A (Baseline CNN) on {IMPROVED['test_images']:,} test images from "
        f"{metrics_bundle['test_set']['leaf_groups']:,} leaf groups that were never seen during training or model selection.",
    )

    acc_delta = (IMPROVED["accuracy"] - BASELINE.get("accuracy", 0.0)) * 100 if BASELINE else 0.0
    f1_delta = (IMPROVED["f1_macro"] - BASELINE.get("f1_macro", 0.0)) * 100 if BASELINE else 0.0
    top3_delta = (IMPROVED["top3_accuracy"] - BASELINE.get("top3_accuracy", 0.0)) * 100 if BASELINE else 0.0
    err_delta = (BASELINE.get("num_errors", 0) - IMPROVED["num_errors"]) if BASELINE else 0

    st.markdown(
        f"""
<div class="stat-grid five">
  <div class="stat-card"><div class="stat-label">Test accuracy</div><div class="stat-value">{fmt_pct(IMPROVED['accuracy'])}</div>
    <div class="stat-sub"><span class="up">▲ {acc_delta:+.2f} pp</span> vs baseline</div></div>
  <div class="stat-card"><div class="stat-label">Macro F1-score</div><div class="stat-value">{fmt_pct(IMPROVED['f1_macro'])}</div>
    <div class="stat-sub"><span class="up">▲ {f1_delta:+.2f} pp</span> vs baseline</div></div>
  <div class="stat-card"><div class="stat-label">Top-3 accuracy</div><div class="stat-value">{fmt_pct(IMPROVED['top3_accuracy'])}</div>
    <div class="stat-sub"><span class="up">▲ {top3_delta:+.2f} pp</span> vs baseline</div></div>
  <div class="stat-card"><div class="stat-label">Weighted F1-score</div><div class="stat-value">{fmt_pct(IMPROVED['f1_weighted'])}</div>
    <div class="stat-sub">Accounts for class frequencies</div></div>
  <div class="stat-card"><div class="stat-label">Test errors</div><div class="stat-value">{IMPROVED['num_errors']:,}</div>
    <div class="stat-sub">{err_delta:+,} fewer than baseline</div></div>
</div>
""",
        unsafe_allow_html=True,
    )

    # ---- Comparison table (curated key rows) ----
    if not comparison_df.empty:
        comp = comparison_df.set_index("key")
        curate = [
            ("accuracy", "Test accuracy", "pct", True),
            ("top3_accuracy", "Top-3 accuracy", "pct", True),
            ("precision_macro", "Macro precision", "pct", True),
            ("recall_macro", "Macro recall", "pct", True),
            ("f1_macro", "Macro F1-score", "pct", True),
            ("f1_weighted", "Weighted F1-score", "pct", True),
            ("test_loss", "Test loss (cross-entropy)", "loss", False),
            ("training_time_sec", "Training time (seconds)", "sec", False),
            ("epochs_run", "Training epochs run", "int", None),
            ("total_params", "Total parameters", "int", False),
            ("model_size_mb", "Model size on disk (MB)", "mb", False),
        ]
        rows = []
        for key, label, fmt_kind, higher in curate:
            if key not in comp.index:
                continue
            r = comp.loc[key]
            bv, iv = float(r["baseline"]), float(r["improved"])
            if fmt_kind == "pct":
                b_txt, i_txt = f"{bv:.2f}%", f"{iv:.2f}%"
                d_txt, d_cls = f"{iv - bv:+.2f} pp", ("pos" if iv >= bv else "neg")
            elif fmt_kind == "loss":
                b_txt, i_txt = f"{bv:.4f}", f"{iv:.4f}"
                d_txt, d_cls = f"{iv - bv:+.4f}", ("pos" if iv <= bv else "neg")
            elif fmt_kind == "sec":
                b_txt, i_txt = f"{bv:,.1f} s", f"{iv:,.1f} s"
                d_txt, d_cls = f"{iv - bv:+,.1f} s", ("pos" if iv <= bv else "neg")
            elif fmt_kind == "mb":
                b_txt, i_txt = f"{bv:.2f} MB", f"{iv:.2f} MB"
                d_txt, d_cls = f"{iv - bv:+.2f} MB", ("pos" if iv <= bv else "neg")
            else:
                b_txt, i_txt = f"{bv:,.0f}", f"{iv:,.0f}"
                d_txt, d_cls = f"{iv - bv:+,.0f}", "muted"
            if higher is None:
                winner_html = '<span class="pill info">Info</span>'
                d_cls = "muted"
            elif r["winner"] == "Improved CNN":
                winner_html = '<span class="pill win">Improved CNN</span>'
            elif r["winner"] == "Baseline CNN":
                winner_html = '<span class="pill lose">Baseline CNN</span>'
            else:
                winner_html = '<span class="pill lose">Tie</span>'
            rows.append([label, b_txt, f"<b>{i_txt}</b>", f'<span class="{d_cls}">{d_txt}</span>', winner_html])
        st.markdown('<div class="section-kicker" style="margin-top:.35rem;">Head-to-head</div>', unsafe_allow_html=True)
        st.markdown(
            render_table(["Metric", "Config A · Baseline CNN", "Config B · Improved CNN", "Change", "Winner"], rows, numeric_cols={1, 2, 3}),
            unsafe_allow_html=True,
        )
        st.caption(
            f"Config A: plain Conv–Pool CNN, no augmentation / BatchNorm / Dropout, {BASELINE.get('epochs_run', '—')} epochs. "
            f"Config B: VGG-style Conv–BN–ReLU blocks, augmentation, Dropout, GlobalAveragePooling, ReduceLROnPlateau and EarlyStopping, "
            f"{IMPROVED['epochs_run']} epochs run (of {IMPROVED['epochs_requested']} requested). "
            "Both use Adam (lr = 0.001), batch size 64 and sparse categorical cross-entropy."
        )

    # ---- Curves & comparison figures ----
    st.markdown('<div class="section-kicker" style="margin-top:.45rem;">Learning dynamics</div>', unsafe_allow_html=True)
    st.image(str(RESULTS_DIR / "comparison_curves.png"), caption="Training / validation accuracy and loss for both configurations.", use_container_width=True)

    fig_col1, fig_col2 = st.columns([1.08, 0.92], gap="large")
    with fig_col1:
        st.image(str(RESULTS_DIR / "model_comparison.png"), caption="Test-set metric comparison: Baseline vs Improved CNN.", use_container_width=True)
    with fig_col2:
        st.markdown('<div class="section-kicker">Error analysis</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title" style="font-size:1.05rem;">Most frequent confusions</div>', unsafe_allow_html=True)
        conf_rows = []
        for _, r in top_confusions_df.head(9).iterrows():
            conf_rows.append([
                html.escape(r["true_label"]),
                html.escape(r["predicted_label"]),
                f"{int(r['count'])}",
                f"{r['percent_of_true_class']:.1f}%",
            ])
        st.markdown(
            render_table(["True class", "Predicted as", "Images", "% of true class"], conf_rows, numeric_cols={2, 3}),
            unsafe_allow_html=True,
        )
        st.caption(
            f"Only {IMPROVED['num_errors']} of {IMPROVED['test_images']:,} test images were misclassified. "
            "Most residual errors are between visually similar diseases on the same crop."
        )

    with st.expander("📈 Per-class F1-score chart (all 38 classes)"):
        st.image(str(RESULTS_DIR / "per_class_f1.png"), use_container_width=True)
    with st.expander("🧩 Confusion matrix (38 × 38, row-normalised — Improved CNN)"):
        st.caption("Each row is a true class; cells show the percentage of its test images predicted as each class (values ≥ 1% annotated).")
        st.image(str(RESULTS_DIR / "confusion_matrix.png"), use_container_width=True)
    with st.expander("🖼️ Sample test predictions (correct and incorrect examples)"):
        st.image(str(RESULTS_DIR / "sample_predictions.png"), use_container_width=True)

    # ---- Per-class metrics explorer ----
    st.markdown('<div class="section-kicker" style="margin-top:.55rem;">Per-class metrics</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title" style="font-size:1.12rem;">Explore results by crop and class</div>', unsafe_allow_html=True)
    crop_options = ["All crops"] + sorted(per_class_df["crop"].unique().tolist())
    filter_col, metric_col = st.columns([1, 2.2])
    with filter_col:
        selected_crop = st.selectbox("Filter by crop", crop_options, key="perf_crop_filter")
    with metric_col:
        st.markdown(
            f'<div class="callout" style="margin-top:1.72rem;"><span class="ico">🌱</span><span>Healthy classes macro F1: '
            f'<b>{fmt_pct(IMPROVED["macro_f1_healthy"])}</b> &nbsp;·&nbsp; Diseased classes macro F1: '
            f'<b>{fmt_pct(IMPROVED["macro_f1_diseased"])}</b> &nbsp;·&nbsp; Model: <b>Improved CNN</b></span></div>',
            unsafe_allow_html=True,
        )
    filtered = per_class_df if selected_crop == "All crops" else per_class_df[per_class_df["crop"] == selected_crop]
    display_df = pd.DataFrame(
        {
            "Class": filtered["pretty_name"].values,
            "Type": np.where(filtered["healthy"].values, "Healthy", "Diseased"),
            "Precision (%)": (filtered["precision"].values * 100).round(2),
            "Recall (%)": (filtered["recall"].values * 100).round(2),
            "F1-score (%)": (filtered["f1"].values * 100).round(2),
            "Test images": filtered["support"].values.astype(int),
        }
    )
    st.dataframe(
        display_df,
        hide_index=True,
        use_container_width=True,
        height=min(440, 44 + 35 * len(display_df)),
        column_config={
            "Precision (%)": st.column_config.NumberColumn(format="%.2f"),
            "Recall (%)": st.column_config.NumberColumn(format="%.2f"),
            "F1-score (%)": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.download_button(
        "⬇️ Download full per-class metrics (CSV)",
        data=per_class_df.to_csv(index=False).encode("utf-8"),
        file_name="per_class_metrics_improved.csv",
        mime="text/csv",
    )

# ===========================================================================
# TAB 3 — DATASET & MODEL
# ===========================================================================
with tab_dataset:
    section_header(
        "Problem, data and architecture",
        "Dataset & model information",
        "PlantVillage is a large, open benchmark of healthy and diseased plant leaves photographed under controlled conditions.",
    )
    n_train = int(split_summary["train_images"].sum())
    n_val = int(split_summary["val_images"].sum())
    n_test = int(split_summary["test_images"].sum())
    n_total = n_train + n_val + n_test
    n_groups = int(split_summary["total_leaf_groups"].sum())
    n_healthy = int((per_class_df["healthy"]).sum())
    st.markdown(
        f"""
<div class="stat-grid five">
  <div class="stat-card"><div class="stat-label">Leaf images</div><div class="stat-value">{n_total:,}</div><div class="stat-sub">all 256 × 256 px colour images</div></div>
  <div class="stat-card"><div class="stat-label">Classes</div><div class="stat-value">38</div><div class="stat-sub">{n_healthy} healthy · {38 - n_healthy} diseased</div></div>
  <div class="stat-card"><div class="stat-label">Crop species</div><div class="stat-value">14</div><div class="stat-sub">26 diseases + healthy states</div></div>
  <div class="stat-card"><div class="stat-label">Split (grouped)</div><div class="stat-value">70/15/15</div><div class="stat-sub">{n_train:,} / {n_val:,} / {n_test:,} images</div></div>
  <div class="stat-card"><div class="stat-label">Leaf groups</div><div class="stat-value">{n_groups:,}</div><div class="stat-sub">0 overlap between splits</div></div>
</div>
""",
        unsafe_allow_html=True,
    )

    ds_col1, ds_col2 = st.columns([1.12, 0.88], gap="large")
    with ds_col1:
        st.markdown("#### Problem overview")
        st.markdown(
            "Plant diseases reduce crop yield and quality, and farmers often detect them only after symptoms spread. "
            "A CNN can learn visual patterns — lesion colour, shape, texture and distribution — directly from leaf images. "
            "This project trains a **custom CNN from scratch** (no transfer learning) to classify a leaf image into one of "
            "**38 PlantVillage classes** and support early crop monitoring."
        )
        st.markdown(
            """
- **Input:** RGB leaf image, resized to 128 × 128 × 3.
- **Output:** probability distribution over 38 classes → predicted crop + condition (healthy/diseased) with confidence.
- **Why PlantVillage?** 54,305 labelled images covering 14 crops and 26 diseases; it is the standard public benchmark introduced by Mohanty et al. (2016).
- **Why a CNN?** Convolutions share weights across the image, preserving spatial structure and learning local disease patterns far more efficiently than a fully connected network.
"""
        )
        st.markdown(
            """
<div class="callout"><span class="ico">📚</span><span><b>Source:</b> PlantVillage Dataset (raw/color), GitHub —
        <a href="https://github.com/spMohanty/PlantVillage-Dataset" target="_blank">spMohanty/PlantVillage-Dataset</a> ·
        Mohanty, Hughes &amp; Salathé (2016), <i>Frontiers in Plant Science</i> 7:1419 · licence CC BY-SA 3.0.</span></div>
""",
            unsafe_allow_html=True,
        )
    with ds_col2:
        st.image(str(RESULTS_DIR / "dataset_samples.png"), caption="Representative PlantVillage leaf images (one per selected class).", use_container_width=True)

    with st.expander("📊 Class distribution across the 38 classes (grouped 70 / 15 / 15 split)"):
        st.image(str(RESULTS_DIR / "class_distribution.png"), width=860)
        st.caption("Class counts are imbalanced; macro-averaged precision, recall and F1 are therefore reported alongside accuracy and weighted F1.")

    st.markdown("<div style='height:.55rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### Preprocessing & leakage-free splitting")
    p_col1, p_col2, p_col3, p_col4 = st.columns(4, gap="medium")
    with p_col1:
        st.markdown("**1 · Decode & resize**  \nAll colour images are decoded as 3-channel RGB and resized to 128 × 128 with bilinear interpolation.")
    with p_col2:
        st.markdown("**2 · Normalise**  \nA built-in `Rescaling(1/255)` layer maps pixel values from [0, 255] to [0, 1], so app and training preprocessing are identical.")
    with p_col3:
        st.markdown("**3 · Augmentation (Config B only)**  \nRandom horizontal/vertical flips, ±28.8° rotation, ±8% translation, ±10% zoom and ±15% contrast — active only while training.")
    with p_col4:
        st.markdown("**4 · Grouped split**  \nOfficial leaf groups (`leaf-map.json`) are assigned as whole units to 70% train / 15% validation / 15% test, preventing same-leaf leakage.")

    st.markdown("<div style='height:.35rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### Custom CNN architectures")
    arch_col1, arch_col2 = st.columns([1.05, 0.95], gap="large")
    with arch_col1:
        if (DOCS_DIR / "architecture_improved.png").exists():
            st.image(str(DOCS_DIR / "architecture_improved.png"), use_container_width=True)
    with arch_col2:
        st.markdown(
            f"""
<div class="arch-grid" style="grid-template-columns:1fr;">
  <div class="arch-card">
    <span class="tag">Config B · deployed model</span>
    <h4>Improved CNN — {IMPROVED['total_params']:,} parameters</h4>
    <p>Input 128×128×3 → Rescaling → 5 augmentation layers → four VGG-style stages (32, 64, 128, 256 filters; each two Conv3×3–BN–ReLU + MaxPool + Dropout) → GlobalAveragePooling → Dense 256 + BN + ReLU + Dropout 0.4 → Softmax 38.</p>
    <div class="chip-row"><span class="chip">Conv 3×3 · same padding</span><span class="chip">BatchNorm</span><span class="chip">ReLU</span><span class="chip">MaxPool 2×2</span><span class="chip">Dropout 0.1–0.4</span><span class="chip">GAP</span><span class="chip">Softmax 38</span></div>
  </div>
  <div class="arch-card">
    <span class="tag">Config A · baseline</span>
    <h4>Baseline CNN — {BASELINE.get('total_params', 0):,} parameters</h4>
    <p>Input 128×128×3 → Rescaling → four Conv3×3–ReLU + MaxPool blocks (32, 64, 128, 128) → Flatten → Dense 256 → Softmax 38. No augmentation, BatchNorm or Dropout.</p>
    <div class="chip-row"><span class="chip">Conv 3×3 · ReLU</span><span class="chip">MaxPool 2×2</span><span class="chip">Flatten</span><span class="chip">Dense 256</span><span class="chip alt">No BN</span><span class="chip alt">No augmentation</span><span class="chip alt">No Dropout</span></div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
<div class="callout" style="margin-top:.75rem;"><span class="ico">🏋️</span><span><b>Training recipe:</b> Adam (lr = 0.001, default β₁/β₂) · sparse categorical cross-entropy · batch size 64 · {BASELINE.get('epochs_run', '—')} epochs (baseline) and {IMPROVED['epochs_run']} epochs (improved; {IMPROVED['epochs_requested']} requested, early stopping patience 5, ReduceLROnPlateau factor 0.5 / patience 2) · seed 42 · device reported during training: {html.escape(str(IMPROVED.get('training_device', 'CPU')))} · TensorFlow {IMPROVED.get('tensorflow_version', '')} / Keras {IMPROVED.get('keras_version', '')}.</span></div>
""",
            unsafe_allow_html=True,
        )

    st.markdown("#### Improvement techniques in Config B")
    improvement_rows = [
        ["Data augmentation", "Flip H/V, rotation, translation, zoom, contrast (on-the-fly)", "Makes the model invariant to leaf orientation and small framing/lighting changes; enlarges the effective training set.", "Reduces overfitting and narrows the train–validation gap."],
        ["Batch Normalization", "After every Conv and Dense layer (before ReLU)", "Normalises activations per mini-batch, stabilises gradients and allows faster, more reliable convergence.", "Higher validation accuracy with fewer parameters and smoother loss."],
        ["Dropout", "0.10 / 0.10 / 0.20 / 0.20 after stages; 0.40 before output", "Randomly deactivates units during training to prevent co-adaptation and memorisation.", "Strong regularisation on the 1.2M-parameter network."],
        ["GlobalAveragePooling", "Replaces Flatten + huge Dense layer", "Aggregates each feature map into one value, cutting parameters and spatial overfitting.", "Model is 10× smaller yet more accurate than baseline."],
        ["ReduceLROnPlateau + EarlyStopping", "Patience 2 on val_loss; patience 5 on val_accuracy", "Lowers the learning rate when progress stalls and stops training at the best generalisation point.", "Saves training time and restores the best weights."],
    ]
    st.markdown(render_table(["Technique", "Where / how", "Why it was selected", "Observed effect"], improvement_rows), unsafe_allow_html=True)

    with st.expander("🧱 Layer-by-layer summary — Improved CNN"):
        layer_csv = DOCS_DIR / "improved_layers.csv"
        if layer_csv.exists():
            layers_df = pd.read_csv(layer_csv)
            st.dataframe(layers_df, hide_index=True, use_container_width=True, height=430)
        else:
            st.code(model.summary(), language="text")
    with st.expander("📄 Dataset information sheet"):
        st.code(read_text_if_exists(DATASET_DIR / "dataset_information.txt", "dataset_information.txt not found."), language="text")

# ===========================================================================
# TAB 4 — ABOUT & LINKS
# ===========================================================================
with tab_about:
    section_header(
        "Project dossier",
        "About this project, CLO mapping & links",
        "CSC-342(L) Artificial Neural Networks and Deep Learning — Final Term Project, Department of Computer Science.",
    )
    ab1, ab2 = st.columns([1.05, 0.95], gap="large")
    with ab1:
        st.markdown(
            f"""
<div class="arch-card">
  <span class="tag">Individual final-term project · CNN-01</span>
  <h4 style="font-size:1.25rem; margin-top:.25rem;">Plant Leaf Disease Classification</h4>
  <p>Classify plant leaf images as healthy or by disease to support crop monitoring using a custom CNN trained from scratch on PlantVillage.</p>
  <div class="side-metric"><span>Student</span><b>Haroon Ajmal Khan Afridi</b></div>
  <div class="side-metric"><span>Registration number</span><b>15181</b></div>
  <div class="side-metric"><span>Course</span><b>CSC-342(L) ANN &amp; Deep Learning</b></div>
  <div class="side-metric"><span>Instructor / Lab Engineer</span><b>Muhammad Salman</b></div>
  <div class="side-metric"><span>Project ID</span><b>CNN-01</b></div>
  <div class="side-metric"><span>Dataset</span><b>PlantVillage (GitHub)</b></div>
  <div class="side-metric"><span>Framework</span><b>TensorFlow {IMPROVED.get('tensorflow_version', '')} · Keras {IMPROVED.get('keras_version', '')}</b></div>
  <div class="side-metric"><span>App framework</span><b>Streamlit</b></div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:.6rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### CLO mapping")
        clo_rows = [
            ["CLO-1", "Problem definition and dataset understanding", "10"],
            ["CLO-2", "Model architecture and design", "15"],
            ["CLO-3", "Coding and implementation", "20"],
            ["CLO-4", "Preprocessing, training & optimisation, Streamlit + GitHub deployment", "35"],
            ["CLO-5", "Evaluation and result analysis, project report, viva", "20"],
        ]
        st.markdown(
            render_table(["CLO", "Assessment component", "Marks"], clo_rows, numeric_cols={2}),
            unsafe_allow_html=True,
        )
        report_path = ROOT_DIR / "Project_Report.pdf"
        if report_path.exists():
            st.download_button(
                "📄 Download the complete Project Report (PDF)",
                data=report_path.read_bytes(),
                file_name="CSC342-Project-15181-PlantLeafDiseaseClassification-Report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
    with ab2:
        st.markdown("#### Links & deployment")
        gh_html = (
            f'<a href="{html.escape(GITHUB_REPO_URL)}" target="_blank">GitHub repository ↗</a>'
            if GITHUB_REPO_URL
            else "<span class='muted'>Added after the repository is published</span>"
        )
        live_html = (
            f'<a href="{html.escape(LIVE_APP_URL)}" target="_blank">Live Streamlit application ↗</a>'
            if LIVE_APP_URL
            else "<span class='muted'>Added after Streamlit Community Cloud deployment</span>"
        )
        st.markdown(
            f"""
<div class="arch-card">
  <span class="tag">Deliverables</span>
  <div class="side-metric"><span>GitHub repository</span><b>{gh_html}</b></div>
  <div class="side-metric"><span>Live Streamlit app</span><b>{live_html}</b></div>
  <div class="side-metric"><span>Project report (PDF)</span><b>Project_Report.pdf · included in repository</b></div>
  <div class="side-metric"><span>Trained model</span><b>models/plant_leaf_cnn.keras</b></div>
  <div class="side-metric"><span>Training notebook</span><b>notebooks/model_training.ipynb</b></div>
  <div class="side-metric"><span>Reproducible pipeline</span><b>src/ + scripts/ + requirements.txt</b></div>
</div>
<div class="arch-card" style="margin-top:.8rem;">
  <span class="tag">Checklist</span>
  <p style="margin-top:.4rem; color:#2e4635;">
  ✅ Custom CNN trained from scratch &nbsp;·&nbsp; ✅ 70/15/15 grouped split &nbsp;·&nbsp; ✅ Augmentation + BatchNorm + Dropout<br>
  ✅ Accuracy, precision, recall, F1, confusion matrix &nbsp;·&nbsp; ✅ Two-configuration comparison<br>
  ✅ Real Streamlit inference with validation, top-3 &amp; Grad-CAM &nbsp;·&nbsp; ✅ GitHub repository &amp; Streamlit deployment &nbsp;·&nbsp; ✅ PDF report</p>
</div>
<div class="callout" style="margin-top:.8rem;"><span class="ico">⚠️</span><span><b>Responsible use:</b> This application is an educational machine-learning demonstration. It is not a clinical, agronomic or regulatory diagnostic system. Always confirm a prediction with a qualified expert before treating crops.</span></div>
""",
            unsafe_allow_html=True,
        )
        st.markdown("#### References")
        st.markdown(
            """
1. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, 7, 1419. https://doi.org/10.3389/fpls.2016.01419
2. Hughes, D. P., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. *arXiv:1511.08060*.
3. PlantVillage Dataset repository: https://github.com/spMohanty/PlantVillage-Dataset
4. TensorFlow & Keras documentation: https://www.tensorflow.org/ and https://keras.io/
5. Streamlit documentation: https://docs.streamlit.io/
6. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
7. Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *ICML*.
8. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
"""
        )

st.markdown(
    """
<div class="footer">
  <b>CSC-342(L) Artificial Neural Networks and Deep Learning</b> · Final Term Project · CNN-01 Plant Leaf Disease Classification<br>
  Haroon Ajmal Khan Afridi (15181) · Course Instructor: Muhammad Salman · Department of Computer Science, City University of Science and Information Technology<br>
  Custom TensorFlow/Keras CNN · Streamlit application · PlantVillage dataset (Mohanty et al., 2016)
</div>
""",
    unsafe_allow_html=True,
)
