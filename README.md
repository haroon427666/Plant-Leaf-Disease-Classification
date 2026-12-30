# 🌿 Plant Leaf Disease Classification using a Custom CNN

**CSC-342(L) Artificial Neural Networks and Deep Learning — Final Term Project**
**Project ID:** CNN-01 · **Student:** Haroon Ajmal Khan Afridi · **Registration No.:** 15181
**Course Instructor / Lab Engineer:** Muhammad Salman
**Department of Computer Science, City University of Science and Information Technology**

A custom **TensorFlow / Keras** Convolutional Neural Network trained **from scratch** on the
[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) dataset to classify a leaf image
into **38 classes** (14 crops · 26 diseases + 12 healthy states), compared against a baseline CNN
and deployed as an interactive **Streamlit** web application.

| Deliverable | Link |
|---|---|
| 🚀 **Live Streamlit application** | [Live Streamlit application](https://plant-leaf-disease-classification.streamlit.app/) |
| 💻 **GitHub repository** | [GitHub repository](https://github.com/haroon427666/Plant-Leaf-Disease-Classification) |
| 📄 **Project report (PDF)** | [`Project_Report.pdf`](Project_Report.pdf) |
| 📓 **Training notebook** | [`notebooks/model_training.ipynb`](notebooks/model_training.ipynb) |
| 🧠 **Trained deployment model** | [`models/plant_leaf_cnn.keras`](models/plant_leaf_cnn.keras) |
| 🛠️ **Editing guide** | [`EDITING_GUIDE.md`](EDITING_GUIDE.md) — change epochs, model, app, links and report |

---

## 📊 Key results

<!-- RESULTS_START -->
| Metric | Config A — Baseline CNN | Config B — Improved CNN (deployed) |
|---|---:|---:|
| Test accuracy | 92.46% | **95.72%** |
| Top-3 accuracy | 98.73% | **99.79%** |
| Macro precision | 91.31% | **95.46%** |
| Macro recall | 89.80% | **94.38%** |
| Macro F1-score | 90.11% | **94.63%** |
| Weighted F1-score | 92.41% | **95.78%** |
| Test loss | 0.3409 | **0.1345** |
| Total parameters | 2,348,006 | **1,251,462** |
| Model size | 9.00 MB | **4.92 MB** |
| Training time | 2.96 min | 33.96 min |
| Epochs run | 15 | 15 (best epoch 15) |
<!-- RESULTS_END -->

All numbers are produced by [`src/evaluate.py`](src/evaluate.py) on the untouched 15% test split.
See [`results/`](results/) for `metrics.json`, classification reports, per-class metrics, confusion
matrices, training curves and the full model comparison table.

> 🛠️ **Want to change something?** Read [`EDITING_GUIDE.md`](EDITING_GUIDE.md) for every setting
> (epochs, batch size, learning rate, architecture, augmentation, app text, links and report)
> and the exact commands to regenerate the results.

---

## 📁 Repository structure

```text
CSC342-Project-15181-PlantLeafDiseaseClassification/
├── app.py                          # Streamlit application (loads the real trained model)
├── EDITING_GUIDE.md                # How to change epochs, model, app, links and report
├── requirements.txt                # Python dependencies (app + scripts)
├── README.md                       # This file
├── Project_Report.pdf              # Final PDF report
├── Dockerfile                      # TensorFlow 2.18 GPU training image
├── .gitignore                      # Excludes raw dataset and local files
├── .streamlit/config.toml          # Streamlit theme / upload settings
├── src/
│   ├── config.py                   # Paths, 38 class names, label helpers, training configs
│   ├── data.py                     # Leaf-group split builder + tf.data pipeline
│   ├── models.py                   # Config A baseline CNN + Config B improved CNN
│   ├── train.py                    # Training loop, callbacks, checkpoints, metadata
│   ├── evaluate.py                 # Test metrics, plots, confusion matrices, comparison
│   ├── gradcam.py                  # Grad-CAM visual explanations
│   └── predict.py                  # Inference helpers used by the app
├── scripts/
│   ├── download_dataset.py         # Stage PlantVillage colour images + metadata
│   ├── prepare_data.py             # Build grouped 70/15/15 splits + dataset audit
│   ├── export_architecture.py      # Layer tables + architecture diagrams
│   ├── prepare_samples.py          # Pick one confident test sample per class for the app
│   ├── capture_screenshots.py      # Playwright screenshots of the live app
│   ├── build_report.py             # Build docs/report.html (and PDF with --pdf)
│   ├── html_to_pdf.py              # Playwright HTML → PDF helper
│   ├── update_readme.py            # Refresh README results table + viva placeholders
│   ├── build_docker_image.ps1      # Build the GPU training image
│   └── run_training_docker.ps1     # Train inside the GPU container
├── notebooks/
│   └── model_training.ipynb        # Guided notebook version of the training pipeline
├── models/
│   ├── plant_leaf_cnn.keras        # Deployed Config B model (copied after training)
│   ├── baseline_cnn.keras          # Best Config A checkpoint
│   ├── improved_cnn.keras          # Best Config B checkpoint
│   ├── deploy_metadata.json        # Deployment model metadata
│   └── *_metadata.json             # Per-config training metadata
├── results/                        # Metrics, reports, CSV tables and figures
├── sample_images/                  # 38 held-out sample leaves used by the demo tab
├── screenshots/                    # Real screenshots of the Streamlit app
├── docs/                           # Report HTML, architecture diagrams, layer tables, viva prep, deployment links
└── dataset/
    ├── raw/color/                  # PlantVillage colour images (NOT committed, 811 MB)
    ├── metadata/                   # leaf-map.json (official physical-leaf groups), README, CITATION
    ├── splits/                     # train.csv, val.csv, test.csv, split_summary.csv
    └── dataset_information.txt     # Data sheet (source, counts, split, per-class table)
```

---

## 🛠️ Editing the project (quick answers)

The full step-by-step guide is in [`EDITING_GUIDE.md`](EDITING_GUIDE.md). Short map:

| I want to change... | Edit this |
|---|---|
| Epochs | `epochs` in `TRAIN_CONFIGS[...]` in `src/config.py`, or add `--epochs N` to the training command |
| Batch size / learning rate / seed / image size | `src/config.py` (`BATCH_SIZE`, `learning_rate`, `SEED`, `IMG_SIZE` + `IMG_SHAPE`) |
| CNN layers / augmentation / dropout | `src/models.py` |
| Callbacks (checkpoint, early stopping, LR schedule) | `src/train.py` and the boolean flags in `src/config.py` |
| App title, theme, upload limits, confidence warnings, branding | `app.py` (top constants and text blocks) and `.streamlit/config.toml` |
| GitHub / live Streamlit links | `docs/deployment.json` (or `GITHUB_REPO_URL` / `LIVE_APP_URL` environment variables) |
| Report title page, text and PDF | `scripts/build_report.py`, `scripts/html_to_pdf.py`, then rebuild |
| Results table in README | Run `python scripts/update_readme.py` after evaluation |

> After changing the model, training settings, data or samples, run the pipeline again:
> **train → evaluate → `prepare_samples.py` → `update_readme.py` → screenshots → report.**

---

## 📦 Dataset — PlantVillage

* **Source:** <https://github.com/spMohanty/PlantVillage-Dataset> (`raw/color` + `leaf_grouping/leaf-map.json`)
* **Paper:** Mohanty, Hughes & Salathé (2016), *Frontiers in Plant Science* 7:1419,
  <https://doi.org/10.3389/fpls.2016.01419>
* **Size used:** **54,305** RGB leaf images (256 × 256 px, 811 MB) across **38 classes**
  (14 crops; 12 healthy classes and 26 disease classes).
* The raw images are intentionally **excluded from Git** (see `.gitignore`); the download/ staging
  script and prepared split manifests (`dataset/splits/*.csv`, ~9 MB) are included.

### Leakage-free 70 / 15 / 15 split

Many PlantVillage images show the **same physical leaf** under different augmentation/versions.
A random image-level split would leak the same leaf into train and test. This project therefore
groups images by physical leaf using the official `leaf-map.json` and assigns **whole leaf groups**
to splits (class-stratified greedy assignment, seed 42):

| Split | Images | Leaf groups | Share |
|---|---:|---:|---:|
| Train | 37,956 | 14,406 | 70.0% |
| Validation | 8,179 | 3,083 | 15.0% |
| Test (held out) | 8,170 | 3,081 | 15.0% |
| **Total** | **54,305** | **20,570** | **100%** |

Overlap between splits is verified to be **0 leaf groups** and **0 duplicate paths**. Exact
per-class counts are in [`dataset/splits/split_summary.csv`](dataset/splits/split_summary.csv) and
[`dataset/dataset_information.txt`](dataset/dataset_information.txt).

---

## ⚙️ Setup

### Option 1 — Local Python environment (app, scripts, CPU inference)

```powershell
cd CSC342-Project-15181-PlantLeafDiseaseClassification
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Python 3.10–3.12 is recommended. `requirements.txt` installs TensorFlow 2.18 (CPU), Streamlit,
NumPy, pandas, scikit-learn, matplotlib, seaborn and Pillow.

### Option 2 — Docker with NVIDIA GPU (what was used for training)

Training was run with TensorFlow 2.18 on an **NVIDIA RTX A1000 Laptop GPU (4 GB)** through Docker
Desktop (`--gpus all`). The plain `tensorflow/tensorflow:2.18.0-gpu` image ships CUDA 12.3 / cuDNN 8
while TensorFlow 2.18 needs CUDA 12.5-era libraries and cuDNN 9; the project therefore uses an image
derived from it with the CUDA 12.9 / cuDNN 9 Python wheels layered in and the evaluation packages installed
(`scripts/build_docker_image.ps1`), or the ready helper `scripts/run_training_docker.ps1`.

```powershell
# 1. Build the derived GPU image once (installs CUDA 12.9 / cuDNN 9 wheels + eval packages)
powershell -ExecutionPolicy Bypass -File scripts/build_docker_image.ps1

# 2. Train both configurations using the GPU, mounting this folder as /app
powershell -ExecutionPolicy Bypass -File scripts/run_training_docker.ps1 -Config both
```

The container runs `python -m src.train --config both` with the project folder mounted at `/app`.
The same commands work without Docker in any environment with a working TensorFlow GPU/CPU install.

---

## 🚀 How to run — full pipeline

All commands are run **from the project root** (`CSC342-Project-15181-PlantLeafDiseaseClassification`).

### 1. Stage the dataset (only if `dataset/raw/color` is missing)

```powershell
# From an existing local clone (fast, no download):
python scripts/download_dataset.py --source "D:\University\ANN & DL (L)\Papar\CSC342-Project-15181-PlantLeafDiseaseClassification\dataset\PlantVillage-Dataset-master"

# Or clone the official repository automatically:
python scripts/download_dataset.py
```

This fills `dataset/raw/color/<Class>/*.JPG` (54,305 images) and copies `leaf-map.json`,
`PlantVillage_README.md` and `CITATION.cff` into `dataset/metadata/`.

### 2. Build the grouped 70/15/15 split and dataset audit

```powershell
python scripts/prepare_data.py
```

Outputs: `dataset/splits/{train,val,test}.csv`, `dataset/splits/split_summary.csv`,
`dataset/dataset_information.txt`, `results/class_distribution.png`, `results/dataset_samples.png`.
The script asserts there is no leaf-group leakage between splits.

### 3. Train the models

```powershell
# Reproduce the final run: 15 epochs for both configurations
python -m src.train --config both --epochs 15

# Or train one configuration only (uses the epochs value from src/config.py: 15 baseline, 20 improved)
python -m src.train --config baseline
python -m src.train --config improved

# Quick smoke test with a reduced epoch count (overrides the configured epochs)
# Warning: this overwrites the improved checkpoint/history; retrain fully afterwards.
python -m src.train --config improved --epochs 1 --no-deploy-copy
```

> The final report run used **15 epochs for both models** (`--epochs 15`). In `src/config.py` the
> baseline default is 15 and the improved default is 20 (it also uses early stopping, so it can stop
> earlier). See [`EDITING_GUIDE.md`](EDITING_GUIDE.md) to change epochs or other training settings.

**What this does**

* Reads `dataset/splits/train.csv` and `val.csv` through the `tf.data` pipeline in `src/data.py`
  (decode → RGB → resize 128×128 → float32 in [0, 255]; the model’s first layer rescales by 1/255).
* Builds the selected architecture from `src/models.py` and trains with:
  `Adam(lr=0.001)`, `SparseCategoricalCrossentropy`, batch size **64**, seed **42**.
  * **Config A (baseline):** 4 × `Conv2D(3×3)–ReLU + MaxPool` (32, 64, 128, 128 filters) → `Flatten`
    → `Dense(256, ReLU)` → `Dense(38, softmax)`. No augmentation, BatchNorm or Dropout. 15 epochs.
  * **Config B (improved):** `Rescaling` → 5 on-the-fly augmentation layers → 4 stages × (2 ×
    `Conv2D–BatchNorm–ReLU` + `MaxPool` + `Dropout`) with 32, 64, 128, 256 filters and dropout
    0.10/0.10/0.20/0.20 → `GlobalAveragePooling2D` → `Dense(256)+BN+ReLU+Dropout(0.40)` →
    `Dense(38, softmax)`. Configured for up to 20 epochs (the final run trained 15 with
    `ModelCheckpoint(val_accuracy)`,
    `ReduceLROnPlateau(val_loss, factor 0.5, patience 2)` and `EarlyStopping(val_accuracy, patience 5,
    restore_best_weights=True)`.
* Saves the best checkpoint to `models/<config>_cnn.keras`, history to
  `results/history_<config>.{csv,json}` and metadata to `models/<config>_metadata.json`.
* For Config B it also copies the best model to `models/plant_leaf_cnn.keras` and writes
  `models/deploy_metadata.json` (this is the model served by the Streamlit app).
* The **test split is never used during training or model selection**.

**Measured training time (this run):** Config A baseline trained for 15 epochs in 2.96 min; Config B improved trained for 15 epochs in 33.96 min (135.8 s/epoch). Both ran on GPU hardware; runtime details are in `models/*_metadata.json`. Exact times are recorded in `results/metrics.json`.

### 4. Evaluate on the held-out test set

```powershell
python -m src.evaluate
```

Outputs in `results/`:

* `metrics.json`, `comparison_table.csv`, `comparison_summary.txt`
* `classification_report_{baseline,improved}.txt`, `per_class_metrics_*.csv`
* `confusion_matrix.png` (row-normalised 38×38, improved), `confusion_matrix_counts.png`,
  `confusion_matrix_baseline.png`, `confusion_matrix_*.csv`, `top_confusions.csv`
* `accuracy.png`, `loss.png` (improved training curves), `baseline_accuracy.png`, `baseline_loss.png`
* `comparison_curves.png`, `model_comparison.png`, `per_class_f1.png`, `sample_predictions.png`
* `test_predictions_{baseline,improved}.csv`

### 5. Prepare demo samples for the app (after evaluation)

```powershell
python scripts/prepare_samples.py
```

Picks one confidently-correct held-out test image per class and writes `sample_images/sample_XX.jpg`
plus `sample_images/samples.json`.

### 6. Run the Streamlit application

```powershell
streamlit run app.py
```

Open <http://localhost:8501>. The app loads `models/plant_leaf_cnn.keras` and performs **real
inference** on uploaded or sample images. See [Streamlit application](#-streamlit-application).

### 7. Optional: architecture exports, screenshots and report

```powershell
python scripts/export_architecture.py        # docs/*_layers.csv + architecture_*.png
python scripts/update_readme.py              # refresh README results table + viva placeholders
python scripts/capture_screenshots.py        # needs app running on http://localhost:8501 + Playwright
python scripts/build_report.py               # docs/report.html
python scripts/html_to_pdf.py docs/report.html Project_Report.pdf   # PDF (needs Playwright)
```

`build_report.py --pdf` also tries to render the PDF, but it needs Playwright in the same Python
environment. If that is not available, use the two-step command above with a Playwright Python.

---

## 🖥️ Streamlit application

`app.py` implements all mandatory interface elements:

* **Title, hero and project overview** — project ID, student, course and live model metrics.
* **Diagnose a Leaf tab** — upload an image (`jpg/jpeg/png/webp/bmp`, max 15 MB, ≥ 32×32 px) or pick
  one of 38 held-out demo samples. Displays the uploaded leaf, predicted crop & condition, healthy vs
  diseased badge, confidence ring, top-3 probability bars, expandable top-5 table, an optional
  **Grad-CAM** heatmap overlay and a per-sample ground-truth check for demo samples.
* **Error handling** — clear messages for missing/corrupt model or artefacts, unsupported or corrupt
  images, undersized/oversized images, files above 15 MB, low-confidence predictions (< 60% warning,
  60–85% info) and inference failures.
* **Model Performance tab** — headline metric cards, full Baseline vs Improved comparison table,
  training/validation curves, metric bar chart, error-analysis table of most frequent confusions,
  expandable confusion matrix, per-class F1 chart, sample predictions and a per-crop metrics explorer
  with CSV download.
* **Dataset & Model tab** — dataset statistics, problem overview, source citation, class distribution,
  preprocessing steps, architecture cards/diagram and an improvement-techniques table.
* **About & Links tab** — CLO mapping, deliverables checklist, GitHub / live app links, responsible-use
  notice, references and a PDF report download button.

```powershell
streamlit run app.py
# optional: streamlit run app.py --server.port 8501
```

On first load the app imports TensorFlow and loads the Keras model (~5–10 s on CPU); subsequent
predictions take well under a second.

---

## ☁️ Deployment

### GitHub

```powershell
git init
git add .
git commit -m "Plant leaf disease classification - custom CNN, Streamlit app and report"
git branch -M main
git remote add origin https://github.com/haroon427666/Plant-Leaf-Disease-Classification.git
git push -u origin main
```

The `.gitignore` excludes the 811 MB raw dataset; everything else needed to run the app
(`models/plant_leaf_cnn.keras`, `results/`, `sample_images/`, `docs/`, `screenshots/`,
`Project_Report.pdf`, split CSVs, metadata) is committed. The trained `.keras` model is ≈ 5 MB (4.92 MB).

### Streamlit Community Cloud

1. Sign in at <https://share.streamlit.io> with GitHub and choose **Create app → Deploy a public app from GitHub**.
2. Repository: `haroon427666/Plant-Leaf-Disease-Classification`, branch `main`, main file `app.py`.
3. Python version 3.11 or 3.12; `requirements.txt` is detected automatically.
4. Deploy. After the app URL is issued, record both links in `docs/deployment.json`:

```json
{
  "github_url": "https://github.com/haroon427666/Plant-Leaf-Disease-Classification",
  "streamlit_url": "https://<your-app>.streamlit.app"
}
```

Reading `docs/deployment.json` (or the `GITHUB_REPO_URL` / `LIVE_APP_URL` environment variables)
automatically enables the link buttons in the app and fills the links in the report. After adding
the URLs, refresh the README/viva and rebuild the report:

```powershell
python scripts/update_readme.py
python scripts/build_report.py
python scripts/html_to_pdf.py docs/report.html Project_Report.pdf
```

---

## 🧠 Training configuration summary

| Item | Config A — Baseline CNN | Config B — Improved CNN |
|---|---|---|
| Input | 128 × 128 × 3 RGB | 128 × 128 × 3 RGB |
| Normalisation | `Rescaling(1/255)` layer | `Rescaling(1/255)` layer |
| Data augmentation | ✗ | ✓ Flip H/V, ±28.8° rotation, ±8% translation, ±10% zoom, ±15% contrast (train only) |
| Convolutional stages | 4 × [Conv3×3–ReLU + MaxPool] (32, 64, 128, 128) | 4 × [2 × (Conv3×3–BN–ReLU) + MaxPool + Dropout] (32, 64, 128, 256) |
| Batch Normalization | ✗ | ✓ after every Conv (momentum 0.9) and in the dense head |
| Dropout | ✗ | 0.10 / 0.10 / 0.20 / 0.20 after stages + 0.40 before output |
| Classifier head | Flatten → Dense 256 → Dense 38 softmax | GlobalAveragePooling2D → Dense 256 + BN + ReLU + Dropout 0.40 → Dense 38 softmax |
| Optimizer / loss | Adam (1e-3) / sparse categorical cross-entropy | Adam (1e-3) / sparse categorical cross-entropy |
| Batch size / epochs | 64 / 15 | 64 / 15 in final run (config default 20, early stopping) |
| Callbacks | ModelCheckpoint (`val_accuracy`) | ModelCheckpoint + ReduceLROnPlateau (`val_loss`, 0.5, patience 2) + EarlyStopping (`val_accuracy`, patience 5, restore best) |
| Approx. parameters | ~2.35 M | ~1.25 M |

Both models are **custom CNNs trained from scratch** — no pre-trained weights or transfer learning
are used. The test split is used exactly once, after training, for final evaluation.

---

## 🔬 Evaluation metrics

* **Accuracy** and **Top-3 accuracy** (fraction of test images whose true class is in the top-3 softmax outputs).
* **Precision, recall and F1-score** — per class, **macro-averaged** (treats all 38 classes equally,
  important because class counts are imbalanced) and **weighted** (support-weighted).
* **Confusion matrix** (38 × 38) — row-normalised proportions and raw counts, saved as PNG + CSV.
* **Test loss** — sparse categorical cross-entropy on the held-out test set.
* **Efficiency** — parameter counts, model size on disk, training/inference time.
* Qualitative error analysis (most frequent confusions, random correct/incorrect sample predictions)
  and Grad-CAM heatmaps.

---

## 📄 Report, notebook & editing guide

* **`Project_Report.pdf`** (built by `scripts/build_report.py`) contains all required sections:
  title page, abstract, introduction, problem statement, objectives, dataset description & source,
  preprocessing, proposed architecture, implementation, training configuration, improvement
  techniques, experimental results, comparison of configurations, metrics & discussion, Streamlit
  screenshots, GitHub & live links, conclusion, limitations & future work, references and appendices.
* **`EDITING_GUIDE.md`** explains how to change epochs, model settings, app content, deployment links,
  README numbers and report text, with the commands to regenerate every output.
* **`docs/viva_prep.md`** has the short pitch, expected questions, numbers to memorise and a demo
  checklist for the viva.
* **`notebooks/model_training.ipynb`** walks through the same pipeline cell by cell (data exploration,
  split audit, model building, training, evaluation, visualisation).

---

## ⚠️ Responsible use & limitations

This project is an **educational machine-learning demonstration**, not a clinical, agronomic or
regulatory diagnostic tool. PlantVillage images are photographed mostly on uniform backgrounds under
controlled conditions; accuracy on real field photos with clutter, shadows or multiple leaves can be
lower. Predictions should always be confirmed by a qualified expert before treating crops.
See the *Limitations & Future Work* section of the report for details.

---

## 📚 References

1. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, 7, 1419. https://doi.org/10.3389/fpls.2016.01419
2. Hughes, D. P., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. *arXiv:1511.08060*.
3. PlantVillage Dataset: https://github.com/spMohanty/PlantVillage-Dataset
4. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
5. Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *ICML*.
6. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *JMLR*, 15(1), 1929–1958.
7. Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *ICLR*.
8. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
9. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
10. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
11. Abadi, M., et al. (2016). TensorFlow: A system for large-scale machine learning. *OSDI*.
12. TensorFlow & Keras documentation: https://www.tensorflow.org/ and https://keras.io/
13. Streamlit documentation: https://docs.streamlit.io/

---

*Prepared for CSC-342(L) Artificial Neural Networks and Deep Learning — Final Term Project, December 2026.*
