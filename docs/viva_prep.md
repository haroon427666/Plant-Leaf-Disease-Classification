# 🎤 Viva / Presentation Preparation — CNN-01 Plant Leaf Disease Classification

**Student:** Haroon Ajmal Khan Afridi · **Reg. No.:** 15181  
**Course:** CSC-342(L) Artificial Neural Networks and Deep Learning  
**Project:** CNN-01 · Plant Leaf Disease Classification (custom CNN, TensorFlow/Keras + Streamlit)

> Numbers marked in `{{...}}` are filled automatically from `results/metrics.json` by
> `scripts/update_readme.py` after training/evaluation.

---

## 1. The 60-second pitch

> “I built a **custom convolutional neural network from scratch** in TensorFlow/Keras that classifies a
> leaf photograph into one of **38 PlantVillage classes** — 14 crops, 26 diseases and 12 healthy states.
> I made sure the evaluation is honest by splitting images **by physical leaf** using the dataset’s
> leaf map, so the same leaf never appears in both training and test. I compared two configurations:
> a plain four-block **baseline CNN** with no regularisation, and an **improved CNN** that adds
> on-the-fly augmentation, Batch Normalization, Dropout, two convolutions per stage,
> GlobalAveragePooling, ReduceLROnPlateau and EarlyStopping. On the untouched test set of 8,170 images
> the improved model reached **95.72% accuracy** and **94.63% macro F1**, compared with
> **92.46%** and **90.11%** for the baseline — while using **46.7% fewer
> parameters**. The improved model is deployed in a **Streamlit app** that performs real inference,
> shows top-3 predictions, confidence warnings and Grad-CAM heat-maps, and includes the full
> evaluation dashboard.”

---

## 2. Problem and objectives (quick answers)

| Question | Short answer |
|---|---|
| What is the task? | Multi-class image classification: input 128×128×3 RGB leaf image → probability over 38 classes. |
| Why is it hard? | Many visually similar diseases on the same crop; strong class imbalance; risk of same-leaf leakage in a naive split; overfitting when training from scratch. |
| Why not transfer learning? | Course requirement is a **custom CNN trained from scratch** with required components (convolution, pooling, resizing/normalisation, augmentation, batch normalisation). Transfer learning is listed as future work. |
| Main objective? | Build, compare and deploy a custom CNN, showing that regularisation/architectural improvements measurably help. |
| Two configurations? | Config A `baseline` (plain CNN) and Config B `improved` (deeper, regularised CNN, deployed). |

---

## 3. Dataset facts

- **Source:** PlantVillage colour images — <https://github.com/spMohanty/PlantVillage-Dataset> (`raw/color`).
- **Paper:** Mohanty, Hughes & Salathé (2016), *Frontiers in Plant Science* 7:1419.
- **Size used:** **54,305** colour images (the README says 54,306 but `raw/color` contains 54,305).
- **Classes:** 38 = 12 healthy + 26 diseases, across 14 crops (apple, blueberry, cherry, corn, grape, orange, peach, bell pepper, potato, raspberry, soybean, squash, strawberry, tomato).
- **Image format:** 256×256 px; 54,304 JPEG RGB + **1 legacy RGBA PNG**; decoded as RGB (`channels=3` in `decode_image`, `.convert("RGB")` in the app).
- **Class imbalance:** largest class has thousands of images, smallest only a few hundred (ratio ≈ 21:1). That is why **macro F1** is reported alongside accuracy.
- **Leakage-free split:** images grouped by **physical leaf** with the official `leaf-map.json` → **20,570 leaf groups**; grouped, class-stratified 70/15/15 split with seed 42.
  - Train: **37,956** images / 14,406 leaf groups
  - Validation: **8,179** images / 3,083 leaf groups
  - Test: **8,170** images / 3,081 leaf groups
  - **0** shared leaf groups between any two splits; **0** duplicate paths.

**Likely question — why group by leaf?** PlantVillage contains multiple augmented copies of the same physical leaf. A random image-level split would put copies of the same leaf in train and test, leaking information and inflating accuracy. Grouping by leaf prevents this.

---

## 4. Preprocessing pipeline

1. **Read & decode** each file as RGB.
2. **Resize** 256×256 → **128×128** (bilinear in training pipeline; Lanczos in app inference).
3. **Keep pixel values in [0, 255]** as float32; normalisation is a **`Rescaling(1/255)` layer inside the model** so training, evaluation and app inference use identical preprocessing.
4. **Augmentation (Config B only):** `RandomFlip` (H+V), `RandomRotation` (±28.8°), `RandomTranslation` (±8%), `RandomZoom` (±10%), `RandomContrast` (±15%) — in-model layers, active only when `training=True`, identity at validation/test/inference.
5. **Batching:** `tf.data` → full shuffle (buffer = all 37,956 training images, re-shuffled every epoch, seed 42, train only) → batch 64 → prefetch AUTOTUNE.

**Why 128×128?** Halves each dimension → 4× less compute/memory than 256×256, fits a 4 GB laptop GPU, leaves lesion patterns visible, and makes app inference fast.

---

## 5. Architecture — Config A (Baseline)

```
Input 128×128×3 → Rescaling(1/255)
→ Conv2D(32, 3×3, same, ReLU) → MaxPool 2×2      → 64×64×32
→ Conv2D(64, 3×3, same, ReLU) → MaxPool 2×2      → 32×32×64
→ Conv2D(128, 3×3, same, ReLU) → MaxPool 2×2     → 16×16×128
→ Conv2D(128, 3×3, same, ReLU) → MaxPool 2×2     → 8×8×128
→ Flatten (8,192) → Dense(256, ReLU) → Dense(38, softmax)
```

- **2,348,006 parameters** (about 2.11 M in the Flatten→Dense layer alone).
- No augmentation, no BatchNorm, no Dropout.
- Trained 15 epochs, Adam 1e-3, batch 64, sparse categorical cross-entropy, ModelCheckpoint on `val_accuracy`.

## 6. Architecture — Config B (Improved, deployed)

```
Input 128×128×3 → Rescaling(1/255) → Data augmentation (5 layers, train only)
Stage 1: Conv3×3(32)–BN–ReLU ×2 → MaxPool 2×2 → Dropout 0.10   → 64×64×32
Stage 2: Conv3×3(64)–BN–ReLU ×2 → MaxPool 2×2 → Dropout 0.10   → 32×32×64
Stage 3: Conv3×3(128)–BN–ReLU ×2 → MaxPool 2×2 → Dropout 0.20  → 16×16×128
Stage 4: Conv3×3(256)–BN–ReLU ×2 → MaxPool 2×2 → Dropout 0.20  → 8×8×256
→ GlobalAveragePooling2D (256)
→ Dense(256) → BatchNorm → ReLU → Dropout 0.40 → Dense(38, softmax)
```

- **1,251,462 parameters** (1,249,030 trainable), ≈ **46.7% fewer** than the baseline.
- 45 layers in total; the last Conv2D is `imp_stage4_conv2_conv` (used for Grad-CAM).
- Configured for up to 20 epochs (the final run trained 15) with ReduceLROnPlateau (`val_loss`, factor 0.5, patience 2) and EarlyStopping (`val_accuracy`, patience 5, restore best weights). Best checkpoint ran 15 epochs, best epoch 15.

---

## 7. Improvement techniques — what each one does and why

| Technique | Exam-style explanation | Effect |
|---|---|---|
| **Data augmentation** | Random geometric/photometric transforms make new synthetic training examples every epoch; layers are inactive at inference. | Reduces overfitting, adds invariance to rotation/flip/scale/brightness, narrows train–val gap. |
| **Batch Normalization** | Normalises each layer’s activations using mini-batch mean/variance (then learns scale γ and shift β); moving averages are used at inference. | Stabilises and speeds up training, allows higher learning rates, mild regularisation. |
| **Dropout** | Randomly zeroes a fraction p of activations during training only (inverted dropout scaling). | Prevents co-adaptation of neurons, reduces overfitting. |
| **Two Conv layers per stage** | Two 3×3 convs have the receptive field of a 5×5 conv with fewer parameters and more non-linearity. | Learns richer features (VGG-style). |
| **GlobalAveragePooling2D** | Averages each H×W feature map into one number → 256-d vector. | Replaces huge Flatten→Dense layer (2.11 M → 0.10 M params), structural regularisation. |
| **ReduceLROnPlateau** | Halves LR when validation loss stops improving for 2 epochs. | Finer convergence once progress stalls. |
| **EarlyStopping** | Stops when val accuracy does not improve for 5 epochs; restores best weights. | Saves time and prevents over-training. |

**Key exam point:** Config B has *lower final training accuracy* than the baseline but *higher validation/test accuracy* — exactly what good regularisation should look like.

---

## 8. Results and comparison

| Metric | Config A — Baseline | Config B — Improved |
|---|---|---|
| Test accuracy | 92.46% | **95.72%** |
| Top-3 accuracy | 98.73% | **99.79%** |
| Macro precision | 91.31% | **95.46%** |
| Macro recall | 89.80% | **94.38%** |
| Macro F1 | 90.11% | **94.63%** |
| Weighted F1 | 92.41% | **95.78%** |
| Test loss | 0.3409 | **0.1345** |
| Total parameters | 2,348,006 | **1,251,462** |
| Model size | 9.00 MB | **4.92 MB** |
| Training time | 2.96 min | 33.96 min |
| Epochs run | 15 | 15 |

- Accuracy gain: **+3.26 pp**, macro F1 gain: **+4.52 pp**, parameter reduction: **46.7%**.
- Best classes (F1 ≥ 0.99): many of the visually distinct healthy classes (e.g. blueberry, raspberry, soybean, grape healthy).
- Weakest classes: usually closely related diseases of the same crop (tomato leaf mould / Septoria / target spot; corn gray leaf spot / northern leaf blight; apple scab / black rot).
- Best improvement from augmentation + dropout + GAP; errors are mostly fine-grained same-crop confusions.
- Top-3 accuracy is much higher than top-1, confirming errors are usually “close”.

**Likely question — why is there a gap between val and test accuracy?** The test set is a separate 15% held-out set of unseen leaves; a small difference is normal sampling variation. The checkpoint was selected on validation only, never on test.

**Why macro F1 and not just accuracy?** Classes are imbalanced (21:1). Accuracy is dominated by large tomato/apple classes; macro F1 gives every class equal weight and exposes poor performance on small classes.

---

## 9. Confusion matrix and error analysis

- Confusion matrix: 38×38; entry (i,j) = images of true class i predicted as j. Row-normalised diagonal = recall.
- Most confusions occur between diseases of the same crop (similar lesions/spots on similar leaves).
- Errors at 128×128 can come from subtle early-stage lesions losing detail at lower resolution.
- Grad-CAM overlay confirms the model generally attends to the leaf/lesion regions rather than the uniform background.

---

## 10. Streamlit application

| Requirement | Where it is implemented |
|---|---|
| Title & overview | Hero header + sidebar: project ID CNN-01, student, course, dataset/model badges, headline metrics. |
| Dataset & model info | Tab **Dataset & Model**: stats, class distribution, samples, preprocessing, architecture cards, improvement table. |
| Input | Tab **Diagnose a Leaf**: upload JPG/JPEG/PNG/WEBP/BMP (≤ 15 MB, ≥ 32×32) or pick one of 38 demo samples. |
| Prediction & result | Crop + condition, healthy/diseased badge, confidence ring, top-3 bars, top-5 table, optional Grad-CAM. |
| Evaluation results | Tab **Model Performance**: metric cards, comparison table, curves, confusion matrices, per-class F1, error table, sample predictions. |
| Error handling | Unsupported/corrupt/oversized/tiny images, missing model/artefacts, low-confidence warnings, Grad-CAM failures — all show clear messages. |
| Real model | Loads `models/plant_leaf_cnn.keras` (real trained checkpoint) via `src/predict.py`. |

**How inference works in the app:** uploaded bytes → Pillow open → EXIF transpose → convert to RGB → resize 128×128 Lanczos → float32 array in [0,255] with batch dim → `model({"leaf_image": arr}, training=False)` → 38 softmax probabilities → top-k + confidence logic + optional Grad-CAM (`tf.GradientTape` on last conv layer `imp_stage4_conv2_conv` using the final-layer logits).

---

## 11. Rapid-fire likely questions

1. **What is a convolution?** A learnable kernel (3×3 here) slides over the image/feature map computing weighted sums + bias; weight sharing preserves spatial locality and gives translation equivariance.
2. **Why MaxPool?** Downsamples feature maps (2×2 → halves H,W), keeps strongest activations, enlarges receptive field, reduces compute/params.
3. **Why ReLU?** Non-linearity; cheap, avoids vanishing gradients compared with sigmoid/tanh.
4. **What does softmax do?** Converts 38 logits into probabilities summing to 1; trained with cross-entropy.
5. **What loss is used?** Sparse categorical cross-entropy (integer labels, no one-hot needed): −log p(true class).
6. **What is Adam?** Adaptive optimiser combining momentum and RMSProp (per-parameter adaptive learning rates).
7. **Batch size and LR?** 64 and 0.001 for both models.
8. **What is overfitting and how do you see it?** Train accuracy ≫ validation accuracy and rising validation loss; mitigated by augmentation, dropout, BN, GAP, early stopping.
9. **Why BatchNorm with momentum 0.9?** Moving averages track mean/variance for inference; momentum controls the update rate of those averages.
10. **Why use He normal initialisation?** Works well with ReLU networks (scales variance by 2/fan_in).
11. **Grad-CAM in one line?** Gradient of the predicted class score w.r.t. the last conv feature maps → channel weights → weighted sum of maps → ReLU → resize and overlay.
12. **Why not use test data for callbacks?** That would leak test information into model selection; only validation is used, test is touched once.
13. **Can the app detect a non-leaf image?** Not explicitly; it always outputs one of 38 classes, but low-confidence warnings alert the user. OOD detection is future work.
14. **How reproducible is it?** Seed 42, deterministic split CSVs, pinned requirements, saved metadata with framework versions and device, Dockerfile, notebook.
15. **What would you improve next?** External field-data validation, transfer learning comparison, class-balanced/focal loss, OOD detection, higher resolution, test-time augmentation, ensembling, mobile TFLite export.

---

## 12. Numbers to memorise

- 54,305 images · 38 classes · 14 crops · 12 healthy / 26 diseases · 20,570 leaf groups
- Split: 37,956 / 8,179 / 8,170 (70 / 15 / 15)
- Input 128×128×3 · batch 64 · Adam 1e-3 · seed 42
- Baseline: 2,348,006 params · 15 epochs
- Improved: 1,251,462 params · 15 epochs (configured up to 20) · best epoch 15
- Test results: accuracy 95.72% · macro F1 94.63% · top-3 99.79%

---

## 13. Demo checklist (before the viva)

- [ ] `streamlit run app.py` starts and loads the model (first load ~5–10 s).
- [ ] Upload a sample leaf from `sample_images/` → prediction + top-3 bars render.
- [ ] Switch to a demo sample → ground-truth check shows ✓.
- [ ] Enable Grad-CAM → heat-map renders.
- [ ] Open **Model Performance** tab → metric cards, comparison table, curves, confusion matrix all load.
- [ ] Open **Dataset & Model** and **About & Links** tabs.
- [ ] Have `Project_Report.pdf`, `README.md` and the notebook ready to show.
- [ ] If internet is available, show the GitHub repo and live Streamlit app.


---

**GitHub repository:** https://github.com/haroon427666/Plant-Leaf-Disease-Classification


---

**GitHub repository:** https://github.com/haroon427666/Plant-Leaf-Disease-Classification

**Live Streamlit app:** https://plant-leaf-disease-classification.streamlit.app/
