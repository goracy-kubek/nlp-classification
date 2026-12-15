import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw"
DATA_OUT = ROOT / "data" / "output"

MODELS = ROOT / "models"
MODEL_NAME = os.environ.get("MODEL_NAME", "model-0.0.1.pkl")

REGRESSION_MODEL = MODELS / "logistic_regression" / MODEL_NAME

TEXT2ID = {
    'позитивная': 1,
    'негативная': 0,
    'нейтральная': 2,
    'мусор': 3
}

ID2TEXT = {value: key for key, value in TEXT2ID.items()}