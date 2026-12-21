import logging
import threading
import time

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from scripts.backend.constants import ID2TEXT, MODEL_TYPE
from scripts.backend.database import init_db
from scripts.backend.model import LOADERS, MODEL_TITLES, TextComment, load_model
from scripts.backend.repository import add_comment, clear_comments, get_comments

logging.basicConfig(level=logging.INFO)

app = FastAPI()

_models = {}
_current = None
_lock = threading.Lock()


class ModelChoice(BaseModel):
    name: str


def _error_text(e: Exception) -> str:
    if isinstance(e, ModuleNotFoundError):
        return f"не установлен пакет «{e.name}». Пересоберите образ бэкенда: docker compose up --build"
    if isinstance(e, FileNotFoundError):
        return f"не найден файл модели: {e.filename}"
    return str(e)


def _activate(name: str) -> float:
    """Load the model if needed, make it current, return load time in seconds."""
    global _current
    if name not in LOADERS:
        raise HTTPException(status_code=404, detail=f"Неизвестная модель «{name}». Доступные: {', '.join(LOADERS)}")
    with _lock:
        start = time.perf_counter()
        if name not in _models:
            try:
                _models[name] = load_model(name)
            except Exception as e:
                logging.exception(f"Failed to load model {name}")
                raise HTTPException(status_code=500, detail=_error_text(e))
        _current = name
        return time.perf_counter() - start


@app.on_event("startup")
def on_startup():
    init_db()
    try:
        _activate(MODEL_TYPE)
    except HTTPException as e:
        # keep the API up: a model can still be chosen in the interface
        logging.error(f"Default model {MODEL_TYPE} not loaded: {e.detail}")


@app.get("/")
def helthcheck():
    return "UP"


@app.get("/models")
def list_models():
    return {
        "available": list(LOADERS),
        "titles": MODEL_TITLES,
        "loaded": list(_models),
        "current": _current,
    }


@app.post("/model")
def select_model(choice: ModelChoice):
    
    seconds = _activate(choice.name)
    logging.info(f"Active model: {choice.name} ({seconds:.2f}s)")
    return {"current": _current, "load_seconds": round(seconds, 2)}


@app.get("/comments")
def list_comments(limit: int = 100):
    return get_comments(limit)


@app.delete("/comments")
def delete_comments():
    try:
        deleted = clear_comments()
    except Exception:
        raise HTTPException(status_code=500, detail="Не удалось очистить историю")
    logging.info(f"Comments cleared: {deleted}")
    return {"deleted": deleted}


@app.post("/predict")
def predict(comment: TextComment):
    logging.info(f'Predict. Received data: {comment}')
    text = comment.text

    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Пустой комментарий не допускается")

    if _current is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")

    logging.info(f"Predict. Predicting with {_current}...")
    prediction = _models[_current].predict([text])[0]
    logging.info("Predict. Received prediction. Saving to DB.")
    add_comment(text, prediction, _current)

    return ID2TEXT[prediction]


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
