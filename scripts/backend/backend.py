import logging
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException
from model import regression_model, TextComment
from constants import ID2TEXT

app = FastAPI()
model = regression_model()

@app.get("/")
def helthcheck():
    return "UP"

@app.post("/predict")
def predict(comment: TextComment):
    logging.info(f'Predict. Received data: {comment}')
    text = comment.text

    if not text or not text.strip():
        raise HTTPException(status_code=404, detail="Empty comment isn't allowed")

    logging.info(f'Predict. Received text: {text}')

    logging.info("Predict. Predicting...")
    res = model.predict([text])[0]
    logging.info("Predict. Received prediction")

    return ID2TEXT[res]