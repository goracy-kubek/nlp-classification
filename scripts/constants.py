from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_OUT = ROOT / "data" / "output"

MODELS = ROOT / "models"

REGRESSION_MODEL = MODELS / "logistic_regression" / "model.pkl"

TEXT2ID = {
    'позитивная': 1,
    'негативная': 0,
    'нейтральная': 2,
    'мусор': 3
}

ID2TEXT = {value: key for key, value in TEXT2ID.items()}