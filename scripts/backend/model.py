import json
import logging
import pickle
import re
from pathlib import Path

from pydantic import BaseModel

from scripts.backend.constants import HF_CACHE, MODEL_TYPE, MODELS, TEXT2ID


class TextComment(BaseModel):
    text: str


class Classifier:
    """Common interface: predict(list[str]) -> list[int] with ids from TEXT2ID."""

    def predict(self, texts):
        raise NotImplementedError


class TfIdfClassifier(Classifier):
    def __init__(self, folder: Path):
        with open(folder / "model.pkl", "rb") as f:
            self.pipeline = pickle.load(f)

    def predict(self, texts):
        return [int(p) for p in self.pipeline.predict([normalize(t) for t in texts])]


class MeanVectorClassifier(Classifier):
    """Mean of the word vectors of a text (text.split()) + LogisticRegression from logreg.pkl."""

    dim: int

    def __init__(self, folder: Path):
        with open(folder / "logreg.pkl", "rb") as f:
            self.clf = pickle.load(f)

    def has(self, word: str) -> bool:
        raise NotImplementedError

    def vector(self, word: str):
        raise NotImplementedError

    def _features(self, text: str):
        import numpy as np

        vectors = [self.vector(w) for w in normalize(text).split() if self.has(w)]
        return np.mean(vectors, axis=0) if vectors else np.zeros(self.dim)

    def predict(self, texts):
        import numpy as np

        X = np.array([self._features(t) for t in texts])
        return [int(p) for p in self.clf.predict(X)]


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
    """facebook/fasttext-ru-vectors: downloaded once (~7 GB) into HF_CACHE, see source.txt."""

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
    def __init__(self, folder: Path):
        import torch
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        config = AutoConfig.for_model(**self._config(folder))
        self.tokenizer = AutoTokenizer.from_pretrained(str(folder), config=config)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(folder), config=config).eval()
        self.max_length = min(512, config.max_position_embeddings)
        # label names in config.json may be lower case ("негативная"); TEXT2ID keys are capitalised
        self.id_map = {int(i): TEXT2ID[name.strip().capitalize()] for i, name in config.id2label.items()}

    @staticmethod
    def _config(folder: Path) -> dict:
        """config.json, with id2label fixed if it was saved the wrong way round ({name: id})."""
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        id2label = config["id2label"]
        if not all(str(key).isdigit() for key in id2label):
            id2label = {str(i): name for name, i in id2label.items()}
        config["id2label"] = id2label
        config["label2id"] = {name: int(i) for i, name in id2label.items()}
        return config

    def predict(self, texts):
        inputs = self.tokenizer(list(texts), padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
        with self.torch.no_grad():
            logits = self.model(**inputs).logits
        return [self.id_map[int(i)] for i in logits.argmax(dim=-1)]

MODEL_TITLES = {
    "tf_idf": "TF-IDF + логистическая регрессия",
    "word2vec_self": "Word2Vec (своя) + логистическая регрессия",
    "word2vec_navec": "Navec + логистическая регрессия",
    "fasttext_self": "fastText (свой) + логистическая регрессия",
    "rubert-tiny2": "BERT rubert-tiny2",
    "rubert-tiny2-optuna": "BERT rubert-tiny2 (Optuna)",
    "rubert_large": "BERT rubert-large",
}

LOADERS = {
    "tf_idf": ("TF-IDF + логистическая регрессия", TfIdfClassifier),
    "word2vec_self": ("Word2Vec (своя) + логистическая регрессия", lambda d: KeyedVectorsClassifier(d, "word2vec.kv")),
    "word2vec_navec": ("Navec + логистическая регрессия", NavecClassifier),
    "fasttext_self": ("fastText (свой) + логистическая регрессия", lambda d: KeyedVectorsClassifier(d, "fasttext.kv")),
    "rubert-tiny2": ("BERT rubert-tiny2", BertClassifier),
    "rubert-tiny2-optuna": ("BERT rubert-tiny2 (Optuna)", BertClassifier),
    "rubert_large": ("BERT rubert-large", BertClassifier),
}


def normalize(text: str) -> str:
    """Same cleaning as scripts/traning/preprocessing.py, so inputs match the training data."""
    try:
        import emoji
        text = emoji.demojize(text, delimiters=(" ", " "), language="ru")
    except ImportError:
        pass
    text = text.lower().replace("ё", "е")
    return re.sub(r"\s+", " ", text).strip()

def load_model(model_type: str = MODEL_TYPE) -> Classifier:
    if model_type not in LOADERS:
        raise ValueError(f"Неизвестная модель «{model_type}». Доступные: {', '.join(LOADERS)}")
    folder = MODELS / model_type
    if not folder.is_dir():
        raise FileNotFoundError(2, "Папка модели не найдена", str(folder))
    logging.info(f"Loading model: {model_type}")
    model = LOADERS[model_type][1](folder)
    logging.info(f"Model loaded: {model_type}")
    return model
