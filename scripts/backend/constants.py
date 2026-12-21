import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw"
DATA_OUT = ROOT / "data" / "output"

MODELS = ROOT / "models"

DEFAULT_MODEL = "tf_idf"
MODEL_TYPE = os.environ.get("MODEL_TYPE", DEFAULT_MODEL)  # model loaded on startup

# Hugging Face downloads (the pretrained fastText vectors, ~7 GB) are cached here,
# inside the mounted models folder, so they survive container rebuilds
HF_CACHE = MODELS / ".hf_cache"

TEXT2ID = {
    'Позитивная': 1,
    'Негативная': 0,
    'Нейтральная': 2,
    'Мусор': 3
}

ID2TEXT = {value: key for key, value in TEXT2ID.items()}