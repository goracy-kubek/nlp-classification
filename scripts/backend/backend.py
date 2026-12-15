import logging
import uvicorn

from pydantic import BaseModel
from fastapi import FastAPI, HTTPException
from scripts.backend.model import regression_model, TextComment
from scripts.backend.constants import ID2TEXT
from scripts.backend.repository import add_comment
from scripts.backend.database import init_db

app = FastAPI()
model = regression_model()

@app.on_event("startup")
def on_startup():
    init_db()

@app.get("/")
def helthcheck():
    return "UP"

@app.post("/predict")
async def predict(comment: TextComment):
    logging.info(f'Predict. Received data: {comment}')
    text = comment.text

    if not text or not text.strip():
        raise HTTPException(status_code=404, detail="Empty comment isn't allowed")

    logging.info(f'Predict. Received text: {text}')
    logging.info("Predict. Predicting...")

    prediction = model.predict([text])[0]
    logging.info("Predict. Received prediction. Saving to DB.")
    add_comment(text, prediction)

    return ID2TEXT[prediction]

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)