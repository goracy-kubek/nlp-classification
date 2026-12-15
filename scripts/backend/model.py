import logging
import pickle
from pydantic import BaseModel
from scripts.backend.constants import REGRESSION_MODEL

class TextComment(BaseModel):
    text: str

def regression_model():
    logging.info("Load model")
    with open(REGRESSION_MODEL, 'rb') as f:
        model = pickle.load(f)
        logging.info(f"Model loaded: {REGRESSION_MODEL}")
        return model