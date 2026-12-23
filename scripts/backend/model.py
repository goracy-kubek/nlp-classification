"""Sentiment classifiers used by the backend.

Every classifier has the same interface: predict(texts) -> label ids from TEXT2ID.
To add a model, write (or reuse) a Classifier and register it in LOADERS below.

Heavy libraries are imported inside the classifiers, so only the chosen model's are loaded.
"""
import json
import logging
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import httpx2
import numpy as np
from pydantic import BaseModel

from scripts.backend.constants import HF_CACHE, MODEL_TYPE, MODELS, TEXT2ID, TRITON_MODELS, TRITON_URL
from scripts.traning.preprocessing import normalize  # same cleaning as the training data


class TextComment(BaseModel):
    text: str


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


# --- Classifiers ---------------------------------------------------------------------------


class Classifier:
    """Common interface of all models."""

    def predict(self, texts: list[str]) -> list[int]:
        raise NotImplementedError


class TfIdfClassifier(Classifier):
    """TF-IDF + logistic regression, saved as one sklearn pipeline."""

    def __init__(self, folder: Path):
        self.pipeline = load_pickle(folder / "model.pkl")

    def predict(self, texts):
        return [int(label) for label in self.pipeline.predict([normalize(text) for text in texts])]


class MeanVectorClassifier(Classifier):
    """Logistic regression on the mean word vector of a text.

    Subclasses load the word vectors: they set `dim` and implement has() and vector().
    """

    dim: int

    def __init__(self, folder: Path):
        self.clf = load_pickle(folder / "logreg.pkl")

    def has(self, word: str) -> bool:
        raise NotImplementedError

    def vector(self, word: str) -> np.ndarray:
        raise NotImplementedError

    def _features(self, text: str) -> np.ndarray:
        vectors = [self.vector(word) for word in normalize(text).split() if self.has(word)]
        return np.mean(vectors, axis=0) if vectors else np.zeros(self.dim)

    def predict(self, texts):
        features = np.array([self._features(text) for text in texts])
        return [int(label) for label in self.clf.predict(features)]


class KeyedVectorsClassifier(MeanVectorClassifier):
    """Self-trained Word2Vec / fastText, saved as gensim KeyedVectors (.kv)."""

    def __init__(self, folder: Path, filename: str):
        from gensim.models import KeyedVectors

        super().__init__(folder)
        self.kv = KeyedVectors.load(str(folder / filename))
        self.dim = self.kv.vector_size

    def has(self, word):
        return word in self.kv

    def vector(self, word):
        return self.kv[word]


class NavecClassifier(MeanVectorClassifier):
    """Pretrained Navec vectors."""

    def __init__(self, folder: Path):
        from navec import Navec

        super().__init__(folder)
        self.navec = Navec.load(str(next(folder.glob("navec_*.tar"))))
        self.dim = self.navec.pq.dim

    def has(self, word):
        return word in self.navec

    def vector(self, word):
        return self.navec[word]


class FastTextPretrainedClassifier(MeanVectorClassifier):
    """facebook/fasttext-ru-vectors: downloaded once (~7 GB) into HF_CACHE, see source.txt.

    Not registered in LOADERS, so it can't be chosen in the interface.
    """

    def __init__(self, folder: Path):
        import fasttext
        from huggingface_hub import hf_hub_download

        super().__init__(folder)
        path = hf_hub_download(repo_id="facebook/fasttext-ru-vectors", filename="model.bin", cache_dir=HF_CACHE)
        self.model = fasttext.load_model(path)
        self.words = set(self.model.words)
        self.dim = self.model.get_dimension()

    def has(self, word):
        return word in self.words

    def vector(self, word):
        return self.model.get_word_vector(word)


class BertClassifier(Classifier):
    """BERT served by Triton: texts are tokenized here, the ONNX model runs there.

    `folder` is the model's folder in the Triton repository. Only config.json and the
    tokenizer files are read from it, and its name must match the model name in Triton.
    """

    BATCH_SIZE = 4  # Triton's default limit for ONNX models without a config.pbtxt
    MAX_TOKENS = 512

    def __init__(self, folder: Path):
        from transformers import AutoConfig, AutoTokenizer

        config = AutoConfig.for_model(**self._read_config(folder))
        self.tokenizer = AutoTokenizer.from_pretrained(str(folder), config=config)
        self.max_length = min(self.MAX_TOKENS, config.max_position_embeddings)
        # model output index -> TEXT2ID id; names in config.json may be lower case ("негативная")
        self.id_map = {int(i): TEXT2ID[name.strip().capitalize()] for i, name in config.id2label.items()}

        self.url = f"{TRITON_URL}/v2/models/{folder.name}"
        self.client = httpx2.Client()
        self._input_names = None  # requested on the first prediction

    def predict(self, texts):
        texts = list(texts)
        labels = []
        for start in range(0, len(texts), self.BATCH_SIZE):
            logits = self._infer(self._tokenize(texts[start:start + self.BATCH_SIZE]))
            labels.extend(self.id_map[int(i)] for i in logits.argmax(axis=-1))
        return labels

    @staticmethod
    def _read_config(folder: Path) -> dict:
        """config.json, with id2label fixed if it was saved the wrong way round ({name: id})."""
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        id2label = config["id2label"]
        if not all(str(key).isdigit() for key in id2label):
            id2label = {str(i): name for name, i in id2label.items()}
        config["id2label"] = id2label
        config["label2id"] = {name: int(i) for i, name in id2label.items()}
        return config

    def _tokenize(self, texts: list[str]) -> dict[str, np.ndarray]:
        """Token arrays by name, only those the ONNX model accepts."""
        encoded = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="np")
        expected = self._expected_inputs()
        return {name: array for name, array in encoded.items() if name in expected}

    def _expected_inputs(self) -> set[str]:
        """Input names of the ONNX model, requested from Triton once."""
        if self._input_names is None:
            response = self.client.get(self.url, timeout=10)
            response.raise_for_status()
            self._input_names = {item["name"] for item in response.json()["inputs"]}
        return self._input_names

    def _infer(self, arrays: dict[str, np.ndarray]) -> np.ndarray:
        """Run one batch in Triton, return logits of shape (texts, labels)."""
        inputs = [
            {
                "name": name,
                "shape": list(array.shape),
                "datatype": "INT64",
                "data": array.astype(np.int64).flatten().tolist(),
            }
            for name, array in arrays.items()
        ]
        response = self.client.post(f"{self.url}/infer", json={"inputs": inputs}, timeout=120)
        response.raise_for_status()
        logits = next(output for output in response.json()["outputs"] if output["name"] == "logits")
        return np.array(logits["data"]).reshape(logits["shape"])


# --- Available models ----------------------------------------------------------------------


class Loader(NamedTuple):
    title: str  # shown in the interface
    create: Callable[[Path], Classifier]  # takes the model's folder
    root: Path = MODELS  # the model's folder is root / <model name>


LOADERS = {
    "tf_idf": Loader("TF-IDF + логистическая регрессия", TfIdfClassifier),
    "word2vec_self": Loader(
        "Word2Vec (своя) + логистическая регрессия", lambda folder: KeyedVectorsClassifier(folder, "word2vec.kv")
    ),
    "word2vec_navec": Loader("Navec + логистическая регрессия", NavecClassifier),
    "fasttext_self": Loader(
        "fastText (свой) + логистическая регрессия", lambda folder: KeyedVectorsClassifier(folder, "fasttext.kv")
    ),
    "rubert-tiny2": Loader("BERT rubert-tiny2", BertClassifier, TRITON_MODELS),
    "rubert-tiny2-optuna": Loader("BERT rubert-tiny2 (Optuna)", BertClassifier, TRITON_MODELS),
    "rubert_large": Loader("BERT rubert-large", BertClassifier, TRITON_MODELS),
}

MODEL_TITLES = {name: loader.title for name, loader in LOADERS.items()}


def load_model(model_type: str = MODEL_TYPE) -> Classifier:
    if model_type not in LOADERS:
        raise ValueError(f"Неизвестная модель «{model_type}». Доступные: {', '.join(LOADERS)}")
    loader = LOADERS[model_type]
    folder = loader.root / model_type
    if not folder.is_dir():
        raise FileNotFoundError(2, "Папка модели не найдена", str(folder))
    logging.info(f"Loading model: {model_type}")
    model = loader.create(folder)
    logging.info(f"Model loaded: {model_type}")
    return model
