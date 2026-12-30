"""Central configuration for the Plant Leaf Disease Classification project.

CSC-342(L) Artificial Neural Networks and Deep Learning
Student: Haroon Ajmal Khan Afridi (Registration No. 15181)
Project: CNN-01 - Plant Leaf Disease Classification
"""

from __future__ import annotations

import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Project paths
# ----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT_DIR / "dataset"
RAW_COLOR_DIR = Path(os.environ.get("PLANTVILLAGE_COLOR_DIR", DATASET_DIR / "raw" / "color"))
SPLITS_DIR = DATASET_DIR / "splits"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
SCREENSHOTS_DIR = ROOT_DIR / "screenshots"
DOCS_DIR = ROOT_DIR / "docs"
SAMPLE_IMAGES_DIR = ROOT_DIR / "sample_images"

# ----------------------------------------------------------------------------
# Reproducibility and image pipeline
# ----------------------------------------------------------------------------
SEED = 42
IMG_SIZE = (128, 128)
IMG_SHAPE = (128, 128, 3)
BATCH_SIZE = 64
VALIDATION_SPLIT = 0.15
TEST_SPLIT = 0.15
TRAIN_SPLIT = 0.70
AUTOTUNE = -1  # tf.data.AUTOTUNE

# Deployment artefacts (preferred model served by the Streamlit app)
DEPLOY_MODEL_NAME = "plant_leaf_cnn.keras"

# ----------------------------------------------------------------------------
# Dataset constants (PlantVillage, 38 classes, alphabetical order)
# ----------------------------------------------------------------------------
CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}

# ----------------------------------------------------------------------------
# Human-readable label metadata
# ----------------------------------------------------------------------------
CROP_DISPLAY = {
    "Apple": "Apple",
    "Blueberry": "Blueberry",
    "Cherry_(including_sour)": "Cherry",
    "Corn_(maize)": "Corn (maize)",
    "Grape": "Grape",
    "Orange": "Orange",
    "Peach": "Peach",
    "Pepper,_bell": "Bell pepper",
    "Potato": "Potato",
    "Raspberry": "Raspberry",
    "Soybean": "Soybean",
    "Squash": "Squash",
    "Strawberry": "Strawberry",
    "Tomato": "Tomato",
}

CONDITION_DISPLAY = {
    "healthy": "Healthy",
    "Apple_scab": "Apple scab",
    "Black_rot": "Black rot",
    "Cedar_apple_rust": "Cedar apple rust",
    "Powdery_mildew": "Powdery mildew",
    "Cercospora_leaf_spot Gray_leaf_spot": "Cercospora / gray leaf spot",
    "Common_rust_": "Common rust",
    "Northern_Leaf_Blight": "Northern leaf blight",
    "Esca_(Black_Measles)": "Esca (black measles)",
    "Leaf_blight_(Isariopsis_Leaf_Spot)": "Leaf blight (Isariopsis leaf spot)",
    "Haunglongbing_(Citrus_greening)": "Huanglongbing (citrus greening)",
    "Bacterial_spot": "Bacterial spot",
    "Early_blight": "Early blight",
    "Late_blight": "Late blight",
    "Leaf_Mold": "Leaf mold",
    "Septoria_leaf_spot": "Septoria leaf spot",
    "Spider_mites Two-spotted_spider_mite": "Spider mites (two-spotted)",
    "Target_Spot": "Target spot",
    "Tomato_Yellow_Leaf_Curl_Virus": "Yellow leaf curl virus",
    "Tomato_mosaic_virus": "Tomato mosaic virus",
    "Leaf_scorch": "Leaf scorch",
}


def split_class_key(class_key: str) -> tuple[str, str]:
    """Return the raw ``(crop, condition)`` parts of a PlantVillage class key."""
    crop, condition = class_key.split("___", 1)
    return crop, condition


def crop_name(class_key: str) -> str:
    crop, _ = split_class_key(class_key)
    return CROP_DISPLAY.get(crop, crop.replace("_", " "))


def condition_name(class_key: str) -> str:
    _, condition = split_class_key(class_key)
    if condition in CONDITION_DISPLAY:
        return CONDITION_DISPLAY[condition]
    return condition.replace("_", " ").strip().capitalize()


def is_healthy(class_key: str) -> bool:
    _, condition = split_class_key(class_key)
    return condition.strip().lower() == "healthy"


def pretty_class_name(class_key: str) -> str:
    """Readable label such as ``Tomato - Early blight``."""
    return f"{crop_name(class_key)} - {condition_name(class_key)}"


# ----------------------------------------------------------------------------
# Training configurations (Config A = baseline, Config B = improved)
# ----------------------------------------------------------------------------
TRAIN_CONFIGS = {
    "baseline": {
        "key": "baseline",
        "name": "Config A - Baseline CNN",
        "short_name": "Baseline CNN",
        "description": (
            "Four plain Conv2D + MaxPooling blocks followed by Flatten and a Dense layer. "
            "No data augmentation, no Batch Normalization and no Dropout."
        ),
        "epochs": 15,
        "batch_size": BATCH_SIZE,
        "learning_rate": 1e-3,
        "augmentation": False,
        "batch_normalization": False,
        "dropout": False,
        "early_stopping": False,
        "reduce_lr": False,
        "optimizer": "Adam",
    },
    "improved": {
        "key": "improved",
        "name": "Config B - Improved CNN",
        "short_name": "Improved CNN",
        "description": (
            "Four VGG-style blocks (Conv-BN-ReLU x2 + MaxPool + Dropout), on-the-fly "
            "augmentation, GlobalAveragePooling, Dense+BN+Dropout head, ReduceLROnPlateau "
            "and EarlyStopping."
        ),
        "epochs": 20,
        "batch_size": BATCH_SIZE,
        "learning_rate": 1e-3,
        "augmentation": True,
        "batch_normalization": True,
        "dropout": True,  # 0.10/0.10/0.20/0.20 per stage + 0.40 in the dense head
        "early_stopping": True,
        "reduce_lr": True,
        "optimizer": "Adam",
    },
}
