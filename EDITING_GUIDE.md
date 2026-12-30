# 🛠️ Editing Guide — Plant Leaf Disease Classification (CNN-01)

**CSC-342(L) Artificial Neural Networks and Deep Learning — Final Term Project**
**Student:** Haroon Ajmal Khan Afridi (Registration No. 15181)

This guide tells you where to change important settings and what to run after a change.
Run all commands from the project root:

```text
CSC342-Project-15181-PlantLeafDiseaseClassification/
```

> **Golden rule:** when you change data, training settings, the model or the sample images,
> run the full chain again:
> **train → evaluate → prepare samples → update README → screenshots → report.**

---

## 1. Quick map — what to edit for each change

| I want to change... | Edit this file | Then run |
|---|---|---|
| Epochs | `src/config.py` (`TRAIN_CONFIGS`) or add `--epochs N` to the train command | Retrain, evaluate, refresh docs |
| Batch size | `src/config.py` (`BATCH_SIZE` or `batch_size` per config) | Retrain, evaluate |
| Learning rate / optimizer / loss | `src/config.py` (`learning_rate`) and `src/models.py` (`compile_model`) | Retrain, evaluate |
| Random seed | `src/config.py` (`SEED`) | `scripts/prepare_data.py`, then retrain |
| Image size | `src/config.py` (`IMG_SIZE` **and** `IMG_SHAPE`) | Export architecture, retrain, evaluate |
| Train / validation / test ratio | `src/config.py` (`TRAIN_SPLIT`, `VALIDATION_SPLIT`, `TEST_SPLIT`) | `scripts/prepare_data.py`, then retrain |
| CNN layers, filters, augmentation, dropout | `src/models.py` | Export architecture, retrain, evaluate |
| Checkpoints, EarlyStopping, ReduceLROnPlateau | `src/train.py` (and the boolean flags in `src/config.py`) | Retrain, evaluate |
| Demo samples in the app | `scripts/prepare_samples.py` or `sample_images/` | `scripts/capture_screenshots.py`, rebuild report |
| App title, theme, upload limits, warnings | `app.py` and `.streamlit/config.toml` | Restart app, recapture screenshots |
| GitHub / live Streamlit links | `docs/deployment.json` (or env vars) | `scripts/update_readme.py`, rebuild report |
| Report text, title page, PDF | `scripts/build_report.py`, `scripts/html_to_pdf.py` | Rebuild report + PDF |
| README results table | Automatic from `results/metrics.json` | `python scripts/update_readme.py` |
| Student name, registration number, course, instructor | Several files (see Section 9) | Recapture screenshots, rebuild report |

---

## 2. Change training settings — `src/config.py`

Open `src/config.py`. All main training values are near the top and in `TRAIN_CONFIGS`.

### 2.1 Epochs

There are two configuration blocks:

| Configuration | Key to edit | Current value |
|---|---|---:|
| Config A — Baseline CNN | `TRAIN_CONFIGS["baseline"]["epochs"]` | `15` |
| Config B — Improved CNN | `TRAIN_CONFIGS["improved"]["epochs"]` | `20` (default; early stopping can finish earlier) |

**Important facts about the current results:**

* The final baseline model ran **15 epochs**.
* The final improved model ran **15 epochs** too. It was trained with the command-line override
  `--epochs 15`; the default in `src/config.py` is still 20.
* The improved model has `EarlyStopping` on `val_accuracy` with patience 5 (it can finish before the
  requested number of epochs).
* The baseline model has **no** early stopping, so it always runs all its epochs.

**Option A — edit the default in `src/config.py`:**

```python
TRAIN_CONFIGS = {
    "baseline": {
        ...
        "epochs": 15,        # change this
        ...
    },
    "improved": {
        ...
        "epochs": 20,        # change this
        ...
    },
}
```

**Option B — override from the command line (no file edit needed):**

```powershell
# Train only the improved model for 25 epochs
python -m src.train --config improved --epochs 25

# Train both models for 15 epochs (the final-run setting)
python -m src.train --config both --epochs 15
```

`--epochs N` applies to every configuration selected by `--config`.
For example, `--config both --epochs 15` gives 15 epochs to both Config A and Config B.

**Docker helper:**

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_training_docker.ps1 -Config improved -Epochs 25
```

**Training time:** on the RTX A1000 Laptop GPU used for this project, one epoch took about
**11.9 s** for the baseline and **135.8 s** for the improved model.
More epochs means more training time.

### 2.2 Batch size and learning rate

```python
BATCH_SIZE = 64          # global default
SEED = 42
```

Each configuration also has its own `batch_size` and `learning_rate` inside `TRAIN_CONFIGS`:

```python
"batch_size": BATCH_SIZE,
"learning_rate": 1e-3,
```

* Change `BATCH_SIZE` to change both models.
* Change `"batch_size"` inside one configuration to change only that model.
* Change `"learning_rate"` inside one configuration to change that model's learning rate.
* The optimizer (Adam) and loss (Sparse Categorical Cross-Entropy) are set in
  `compile_model()` in `src/models.py`.

### 2.3 Random seed

`SEED = 42` is used for:

* the grouped train / validation / test split,
* weight initialisation,
* data augmentation and training shuffle,
* random choices in evaluation plots.

If you change `SEED`, run `python scripts/prepare_data.py` again first (the split changes), then
retrain **both** models and evaluate again.

### 2.4 Image size

```python
IMG_SIZE = (128, 128)
IMG_SHAPE = (128, 128, 3)
```

These two values must always match. For example, to use 224 × 224:

```python
IMG_SIZE = (224, 224)
IMG_SHAPE = (224, 224, 3)
```

Then:

1. Retrain both models.
2. Run `python scripts/export_architecture.py`.
3. Run `python -m src.evaluate`.
4. Check text that mentions `128 × 128` in `app.py`, `README.md`, `docs/viva_prep.md`,
   `scripts/build_report.py`, `scripts/export_architecture.py` and the notebook.

Larger images use more GPU memory and time. The project was trained on a 4 GB laptop GPU at 128 × 128.

### 2.5 Train / validation / test split ratios

```python
VALIDATION_SPLIT = 0.15
TEST_SPLIT = 0.15
TRAIN_SPLIT = 0.70
```

Keep the three values adding up to 1.0. After changing them, run
`python scripts/prepare_data.py`, then retrain and evaluate. Old models are not valid for a new split.

### 2.6 Mixed precision

On a GPU, training uses `mixed_float16` by default to save memory and speed up training.
Set the environment variable `PLANT_MIXED_PRECISION=0` before training to force pure `float32`.

---

## 3. Change the model, augmentation or callbacks

### 3.1 CNN architecture — `src/models.py`

* **Baseline (`build_baseline_cnn`)**
  * Filters: `[32, 64, 128, 128]` (one Conv + MaxPool per stage).
  * Classifier: `Flatten` → `Dense(256, ReLU)` → `Dense(38, softmax)`.
  * No BatchNorm, no Dropout, no augmentation.
* **Improved (`build_improved_cnn`)**
  * Filters: `[32, 64, 128, 256]` (two Conv–BN–ReLU per stage).
  * Dropout per stage: `stage_dropout = {1: 0.10, 2: 0.10, 3: 0.20, 4: 0.20}`.
  * Head: `GlobalAveragePooling2D` → `Dense(256)` + BatchNorm + ReLU + `Dropout(0.40)` →
    `Dense(num_classes, softmax)`.
  * `num_classes` comes from `NUM_CLASSES` (38) in `src/config.py`.

To change the number of filters, edit the filter list in `build_improved_cnn` (or
`build_baseline_cnn`). To change the number of Conv layers per stage, copy or remove a
`_conv_bn_relu(...)` call.

> Keep the final layer a `Dense` layer with `softmax`. Grad-CAM (`src/gradcam.py`) reads the logits
> from that final Dense layer. If you change the head to a different type of layer, also update
> `src/gradcam.py`.

### 3.2 Data augmentation — `src/models.py`, `add_augmentation_layers()`

Current settings:

| Layer | Current value | Meaning |
|---|---|---|
| `RandomFlip` | `horizontal_and_vertical` | Random horizontal / vertical flip |
| `RandomRotation(factor=0.08)` | 0.08 × 360° = ±28.8° | Random rotation |
| `RandomTranslation` | `0.08` height, `0.08` width | Move image up to ±8% |
| `RandomZoom` | `0.10` height, `0.10` width | Zoom up to ±10% |
| `RandomContrast` | `0.15` | Change contrast by ±15% |

These layers are active only during training. They are the identity at validation, test and app
inference, so the deployed model does not need any special preprocessing.

To turn augmentation off on the improved model, remove the `x = add_augmentation_layers(x)` line.
The boolean flags in `src/config.py` (`augmentation`, `batch_normalization`, `dropout`) are written
to metadata and shown in docs; keep them true/false to match what the model really uses.

### 3.3 Callbacks — `src/train.py`

| Callback | Current setting | Where |
|---|---|---|
| `ModelCheckpoint` | monitors `val_accuracy`, saves the best model only | always used |
| `CSVLogger` | writes `results/history_<config>.csv` | always used |
| `ReduceLROnPlateau` | monitors `val_loss`, factor 0.5, patience 2, min LR 1e-6 | when `reduce_lr` is true (improved) |
| `EarlyStopping` | monitors `val_accuracy`, patience 5, `min_delta=1e-4`, restores best weights | when `early_stopping` is true (improved) |

Change patience, factor or `min_delta` directly in `src/train.py`.
To turn a callback off for a configuration, set `"reduce_lr": False` or `"early_stopping": False`
in `TRAIN_CONFIGS` in `src/config.py`.

### 3.4 After changing the model

Run:

```powershell
python scripts/export_architecture.py   # new layer tables and diagrams
python -m src.train --config both       # retrain (use --epochs N if needed)
python -m src.evaluate                  # new metrics, plots, confusion matrices
python scripts/prepare_samples.py       # new demo samples
python scripts/update_readme.py         # refresh README results table
```

Then check hard-coded architecture text in `app.py`, `README.md`, `docs/viva_prep.md` and
`scripts/build_report.py` (for example layer counts, filter sizes, parameter numbers and feature-map
sizes). Rebuild the screenshots and the report.

---

## 4. Rebuild after a training change (full workflow)

Use this when you change epochs, batch size, learning rate, augmentation, dropout, architecture or
the dataset split.

```powershell
# 1. Optional only for a quick test (see warning below)
python -m src.train --config improved --epochs 1 --no-deploy-copy

# 2. Train the real models
python -m src.train --config baseline
python -m src.train --config improved
#    or reproduce the final 15 / 15 epoch run:
#    python -m src.train --config both --epochs 15

# 3. Evaluate on the held-out test set
python -m src.evaluate

# 4. Rebuild demo samples used by the app
python scripts/prepare_samples.py

# 5. Refresh README results table and viva placeholders
python scripts/update_readme.py

# 6. Architecture exports (only if the model/input size changed)
python scripts/export_architecture.py

# 7. Recapture app screenshots (the app must be running first)
streamlit run app.py
#    in a second terminal:
python scripts/capture_screenshots.py --url http://localhost:8501

# 8. Rebuild the report HTML and PDF
python scripts/build_report.py
python scripts/html_to_pdf.py docs/report.html Project_Report.pdf
```

**Warning about the smoke test:** `--epochs 1 --no-deploy-copy` still overwrites
`models/improved_cnn.keras`, `models/improved_metadata.json`, `results/history_improved.*` and
`results/metrics.json` after you evaluate. Run the full training again afterwards (or first copy
those files to a backup folder). `--no-deploy-copy` only protects `models/plant_leaf_cnn.keras` and
`models/deploy_metadata.json`.

**What each command writes:**

| Command | Main outputs |
|---|---|
| `python -m src.train --config baseline` | `models/baseline_cnn.keras`, `models/baseline_metadata.json`, `results/history_baseline.{csv,json}` |
| `python -m src.train --config improved` | `models/improved_cnn.keras`, `models/improved_metadata.json`, `results/history_improved.{csv,json}`, and copies the model to `models/plant_leaf_cnn.keras` + `models/deploy_metadata.json` |
| `python -m src.evaluate` | `results/metrics.json`, `comparison_table.csv`, `comparison_summary.txt`, classification reports, per-class CSVs, confusion matrices, plots, `test_predictions_*.csv`, `top_confusions*.csv` |
| `python scripts/prepare_samples.py` | `sample_images/sample_01.jpg` … `sample_38.jpg`, `sample_images/samples.json` |
| `python scripts/update_readme.py` | Results table in `README.md`; deployment links; `{{PLACEHOLDER}}` tokens in `docs/viva_prep.md` if present |
| `python scripts/export_architecture.py` | `docs/baseline_layers.csv`, `docs/improved_layers.csv`, model summaries, `docs/architecture_*.png` |
| `python scripts/capture_screenshots.py` | 8 PNG screenshots in `screenshots/` |
| `python scripts/build_report.py` | `docs/report.html` |
| `python scripts/html_to_pdf.py …` | `Project_Report.pdf` |

**Streamlit cache:** the app caches the model and result files. After retraining, stop the app
(`Ctrl+C`) and start it again so it loads the new files.

---

## 5. Dataset, split files and classes

### 5.1 Dataset location

* Default colour image folder: `dataset/raw/color/<Class_Name>/*.JPG`.
* Set the environment variable `PLANTVILLAGE_COLOR_DIR` to use a different folder without editing
  `src/config.py`.
* To stage the dataset again from an existing clone:

```powershell
python scripts/download_dataset.py --source "D:\path\to\PlantVillage-Dataset-master"
```

* To clone from GitHub instead:

```powershell
python scripts/download_dataset.py
```

The raw images are excluded from Git by `.gitignore` because they are about 811 MB.

### 5.2 Split files

`dataset/splits/train.csv`, `val.csv`, `test.csv` and `split_summary.csv` are generated by:

```powershell
python scripts/prepare_data.py
```

This script:

* groups images by physical leaf using `dataset/metadata/leaf-map.json` (no same-leaf leakage),
* writes the grouped 70 / 15 / 15 split with seed 42,
* writes `dataset/dataset_information.txt`, `results/class_distribution.png` and
  `results/dataset_samples.png`.

**Do not edit split CSV files by hand.** Change the seed or ratios in `src/config.py` and run the
script again. The app reads `dataset/splits/split_summary.csv`, so keep the generated files.

### 5.3 Add or remove a class (advanced)

1. Make sure the raw dataset has the matching class folder under `dataset/raw/color/`.
2. Edit `CLASS_NAMES` in `src/config.py` in **alphabetical order**. Use the exact PlantVillage folder
   names, with three underscores between crop and condition (for example `Tomato___Early_blight`).
3. Add display names to `CROP_DISPLAY` / `CONDITION_DISPLAY` if the new crop or condition is not
   listed there.
4. `NUM_CLASSES` is calculated from `CLASS_NAMES`, and the output layer uses it automatically.
5. Run `python scripts/prepare_data.py`, then retrain both models, evaluate, prepare samples, export
   architecture, update README and rebuild the report.
6. Update text that says **38 classes**, **14 crops**, **26 diseases** or **12 healthy states** in
   `app.py`, `README.md`, `docs/viva_prep.md` and `scripts/build_report.py`.

The evaluation script and report are written for the two configurations `baseline` and `improved`.
Adding a third configuration needs extra edits in `src/evaluate.py`, `app.py` and
`scripts/build_report.py`.

---

## 6. Change the Streamlit app — `app.py` and `.streamlit/config.toml`

### 6.1 Run the app

```powershell
streamlit run app.py
```

Open <http://localhost:8501>. On this PC the ready Python is
`E:\py312\python.exe -m streamlit run app.py`.

### 6.2 Settings near the top of `app.py`

| Setting | Current value | What it does |
|---|---|---|
| `MAX_UPLOAD_MB` | `15` | Maximum upload size shown and checked in the app |
| `MIN_IMAGE_SIDE` | `32` | Reject images smaller than 32 × 32 px |
| `MAX_IMAGE_SIDE` | `8000` | Reject images larger than 8000 px on a side |
| `SAMPLE_CLASSES_ORDER` | 5 class names | Preferred first demo samples in "Try a sample leaf" |

Keep `MAX_UPLOAD_MB` equal to `maxUploadSize = 15` in `.streamlit/config.toml`.

### 6.3 Theme and upload limit — `.streamlit/config.toml`

```toml
[theme]
base = "light"
primaryColor = "#2e7d32"
backgroundColor = "#f4f8f1"
secondaryBackgroundColor = "#e8f1e5"
textColor = "#17251b"
font = "sans serif"

[server]
maxUploadSize = 15
```

Change the colors there. The detailed layout and card styles are in the `<style>` block near the top
of `app.py`.

### 6.4 Page title and tab icon

At the top of `app.py`:

```python
st.set_page_config(
    page_title="PlantLeaf AI | Plant Leaf Disease Classification",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)
```

Edit these values to change the browser title, tab icon, page width or sidebar state.

### 6.5 Confidence warnings

Inside the **Diagnose a Leaf** tab, search for:

```python
if conf_pct < 60:
    st.warning(...)
elif conf_pct < 85:
    st.info(...)
```

Change `60` and `85` (and the message text) if you want different warning levels.

### 6.6 Branding, names and text

These are hard-coded HTML blocks in `app.py`:

* sidebar brand, project facts and footer,
* hero title, badges and student / instructor lines,
* tab names and section text,
* Model Performance captions,
* Dataset & Model cards and improvement table,
* About & Links dossier, CLO table, deliverables checklist, references and footer.

Search `app.py` for the old text and replace it. Prefer the dynamic values where they exist:
for example metrics come from `results/metrics.json`, metadata from `models/deploy_metadata.json`,
and class names from `src/config.py`.

### 6.7 Demo samples

`scripts/prepare_samples.py` selects one correctly-classified, high-confidence test image per class
from `results/test_predictions_improved.csv` and writes `sample_images/sample_XX.jpg` plus
`sample_images/samples.json`. Run it again after evaluation.

If you want different samples, edit the selection logic in `scripts/prepare_samples.py`.
If you replace images manually, keep the same keys in `samples.json`:
`file`, `class_name`, `pretty_name`, `crop`, `condition`, `healthy`, `test_confidence`,
`source_test_image`.

### 6.8 Model used by the app

The app loads `models/plant_leaf_cnn.keras`. The file name is set by `DEPLOY_MODEL_NAME` in
`src/config.py`. Training Config B copies its best checkpoint to that file automatically.
To deploy a different model, copy it to `models/plant_leaf_cnn.keras` and update the metadata and
text that describe the deployed model (normally it is always the improved CNN).

### 6.9 After changing the app

1. Restart Streamlit (`Ctrl+C`, then run it again).
2. Recapture screenshots with `python scripts/capture_screenshots.py`.
3. Rebuild the report (the report embeds the screenshots).

---

## 7. Change GitHub / live app links and deploy

Put the two public URLs in `docs/deployment.json`:

```json
{
  "github_url": "https://github.com/haroon427666/Plant-Leaf-Disease-Classification",
  "streamlit_url": "https://<your-app-name>.streamlit.app"
}
```

You can also set environment variables `GITHUB_REPO_URL` and `LIVE_APP_URL`; they override the file.

The app reads these values at startup. Restart the app after editing the file.
Then refresh the README and report:

```powershell
python scripts/update_readme.py
python scripts/build_report.py
python scripts/html_to_pdf.py docs/report.html Project_Report.pdf
```

`scripts/update_readme.py` updates the two link rows in `README.md` only when the URLs are not empty.
The report's GitHub / deployment section also reads `docs/deployment.json`.

**GitHub steps (from the project root — the repository is already published, so run these only for a new repository):**

```powershell
git init
git add .
git commit -m "Plant leaf disease classification - custom CNN, Streamlit app and report"
git branch -M main
git remote add origin https://github.com/haroon427666/Plant-Leaf-Disease-Classification.git
git push -u origin main
```

**Streamlit Community Cloud steps:**

1. Sign in at <https://share.streamlit.io> with GitHub.
2. Choose **Create app → Deploy a public app from GitHub**.
3. Repository: `haroon427666/Plant-Leaf-Disease-Classification`, branch `main`,
   main file `app.py`.
4. Python 3.11 or 3.12; `requirements.txt` is detected automatically.
5. Deploy, copy the app URL, and write both URLs into `docs/deployment.json`.

The repository is published at <https://github.com/haroon427666/Plant-Leaf-Disease-Classification>,
so the README, report and app already show the GitHub link. The live Streamlit link stays a
placeholder until you deploy on Streamlit Community Cloud and write its URL in `docs/deployment.json`.

---

## 8. Change the report, README or viva notes

### 8.1 Report — `scripts/build_report.py`

`scripts/build_report.py` reads `results/`, `models/`, `docs/`, `screenshots/` and
`docs/deployment.json`. Most numbers are read from the result files.

Some text is fixed and may need manual edits after a big change:

* title page (university, department, course, student, instructor, project title) near
  `def title_page(...)`;
* the abstract says the baseline was trained for 15 epochs;
* architecture descriptions and improvement tables mention specific layers, filters and sizes;
* appendix text has the repository tree and command list;
* the date comes from `date.today()`.

Build HTML and PDF:

```powershell
python scripts/build_report.py
python scripts/html_to_pdf.py docs/report.html Project_Report.pdf
```

`python scripts/build_report.py --pdf` also tries to render the PDF, but it needs Playwright in the
same Python environment. If that fails, use `scripts/html_to_pdf.py` with a Python that has
Playwright installed.

### 8.2 PDF header / footer — `scripts/html_to_pdf.py`

The page header and footer (course name, student name, registration number) are in the `HEADER` and
`FOOTER` strings at the top of `scripts/html_to_pdf.py`. Edit them, then render the PDF again.

### 8.3 README — `README.md` and `scripts/update_readme.py`

After training and evaluation, run:

```powershell
python scripts/update_readme.py
```

It refreshes:

* the results table between `<!-- RESULTS_START -->` and `<!-- RESULTS_END -->` in `README.md`,
* the two link rows when `docs/deployment.json` has URLs,
* the measured training-time paragraph,
* any remaining `{{PLACEHOLDER}}` tokens in `docs/viva_prep.md`.

It does **not** rewrite every fixed sentence in `README.md` or `docs/viva_prep.md`.
After retraining, check and update old numbers in:

* `README.md`: "What this does", training configuration summary table, pipeline epoch notes;
* `docs/viva_prep.md`: results and comparison table, "Numbers to memorise", architecture section;
* `scripts/build_report.py`: fixed narrative sentences such as the 15-epoch abstract line.

### 8.4 Viva notes — `docs/viva_prep.md`

Contains the 60-second pitch, dataset and architecture facts, results table, likely questions and a
demo checklist. Update the numbers after a new training run.

### 8.5 Screenshots — `scripts/capture_screenshots.py`

Requires the app running on <http://localhost:8501> and Playwright. It writes:

* `application.png`
* `prediction.png`
* `gradcam.png`
* `performance.png`
* `performance_charts.png`
* `dataset_model.png`
* `dataset_model_arch.png`
* `about_links.png`

Then rebuild the report so the new screenshots appear in the PDF.

### 8.6 Notebook — `notebooks/model_training.ipynb`

A guided walkthrough of the full pipeline. If you change the pipeline, update the matching code
cells in the notebook too. It is not executed automatically.

---

## 9. Change student / course details

Search and replace these strings across the project:

* `Haroon Ajmal Khan Afridi`
* `15181`
* `Muhammad Salman`
* `CNN-01`
* `CSC-342(L)`
* `City University of Science and Information Technology`

Main files that contain them:

* `app.py`
* `README.md`
* `EDITING_GUIDE.md`
* `docs/viva_prep.md`
* `scripts/build_report.py`
* `scripts/html_to_pdf.py`
* `src/config.py` (top docstring)
* `requirements.txt` (comment header)
* `notebooks/model_training.ipynb`
* `dataset/dataset_information.txt` (generated; change `scripts/prepare_data.py` if needed)
* `results/metrics.json` (generated by `src/evaluate.py`; update the `"project"` block there and
  re-evaluate if needed)

After the edits, recapture the screenshots and rebuild `docs/report.html` and `Project_Report.pdf`.

---

## 10. Generated files — do not edit by hand

These files are outputs of scripts. Edit the source or config, then run the script again.

| Folder / files | Generated by |
|---|---|
| `dataset/splits/*.csv`, `dataset/dataset_information.txt` | `scripts/prepare_data.py` |
| `models/*.keras`, `models/*_metadata.json` | `src/train.py` |
| `results/metrics.json`, `comparison_table.csv`, reports, plots, predictions | `src/evaluate.py` |
| `results/history_*.csv`, `results/history_*.json` | `src/train.py` |
| `docs/*_layers.csv`, `docs/model_summary_*.txt`, `docs/architecture_*.png` | `scripts/export_architecture.py` |
| `sample_images/sample_*.jpg`, `sample_images/samples.json` | `scripts/prepare_samples.py` |
| `screenshots/*.png` | `scripts/capture_screenshots.py` |
| `docs/report.html`, `Project_Report.pdf` | `scripts/build_report.py`, `scripts/html_to_pdf.py` |
| Results table and links in `README.md` | `scripts/update_readme.py` |

Do not delete these files from the repository: the app and report need `models/`, `results/`,
`sample_images/`, `docs/`, `screenshots/`, `Project_Report.pdf` and `dataset/splits/`.

---

## 11. Commands used on this PC

The project works with normal `python` on any machine after `pip install -r requirements.txt`.
On this PC two ready environments were used:

| Task | Python to use |
|---|---|
| Training, evaluation, samples, Streamlit app, report HTML | `E:\py312\python.exe` |
| Screenshots and HTML → PDF (Playwright) | `E:\AI\Python\python.exe` |

Examples:

```powershell
# Run the app on this PC
E:\py312\python.exe -m streamlit run app.py

# Rebuild report HTML, then PDF with Playwright
E:\py312\python.exe scripts\build_report.py
E:\AI\Python\python.exe scripts\html_to_pdf.py docs\report.html Project_Report.pdf

# Capture screenshots (app must be running)
E:\AI\Python\python.exe scripts\capture_screenshots.py --url http://localhost:8501
```

Measured facts of the current final run (for reference):

* Dataset: **54,305** images, **38** classes, **20,570** leaf groups.
* Split: **37,956 / 8,179 / 8,170** images (70 / 15 / 15).
* Baseline: **15 epochs**, 2,348,006 parameters, 9.00 MB, 2.96 min.
* Improved: **15 epochs** run (command used `--epochs 15`; config default 20),
  1,251,462 parameters, 4.92 MB, 33.96 min, best epoch 15.
* Test results: baseline **92.46%** accuracy / **90.11%** macro F1;
  improved **95.72%** accuracy / **94.63%** macro F1 / **99.79%** top-3 accuracy.

---

## 12. Common problems and fixes

| Problem | Fix |
|---|---|
| App says the model or artefacts are missing | Train and evaluate first; check `models/plant_leaf_cnn.keras` and `results/metrics.json` exist. |
| App shows old metrics after retraining | Stop the Streamlit server and start it again (it caches the model and result files). |
| Report PDF is missing or old | Run `scripts/build_report.py`, then `scripts/html_to_pdf.py` with a Playwright Python. |
| `html_to_pdf.py` fails with `No module named playwright` | Use the Playwright Python (`E:\AI\Python\python.exe` on this PC) or install Playwright. |
| README results table has old numbers | Run `python scripts/update_readme.py`. |
| README measured training time has old numbers | `update_readme.py` updates it; if you changed the wording, update the line by hand. |
| Dataset split error or missing images | Make sure `dataset/raw/color/` has all 38 class folders, then run `scripts/prepare_data.py`. |
| Training is very slow | Check that the GPU is used (TensorFlow GPU or Docker with `--gpus all`); reduce `IMG_SIZE` or epochs for quick tests. |
| Grad-CAM overlay is blank or weak | `src/gradcam.py` uses the logits of the final Dense softmax layer and float32 heatmap maths; keep a Dense softmax output layer. Try an image with lower confidence. |
| `streamlit` or `tensorflow` is not found | Activate the right environment or use the full path to `python.exe`. |
| GitHub push asks for login | Sign in with Git Credential Manager or use a personal access token; `gh` CLI is not installed on this PC. |
