import re
import numpy as np

sentd = [
    "The car is driven on the road",
    "The truck is driven on the highway"
]

class TfIdf:
    def __init__(self, regex = r'\b\w+\b'):
        self.regex = regex

    def _tokenize(self, text):
        return re.findall(self.regex, text.lower())

    def fit(self, texts):
        merge_dict = {}

        for text in texts:
            for word in set(self._tokenize(text)):
                merge_dict[word] = merge_dict.get(word, 0) + 1

        N = len(texts)
        
        self.vocab = []
        self.idf = np.zeros(len(merge_dict))

        for i, (key, value) in enumerate(sorted(merge_dict.items())):
            self.vocab.append(key)
            self.idf[i] = (0 if value == 0 else np.log10(N / value))

        return self

    def fit_transform(self, texts):
        return self.fit(texts).transform(texts)

    def transform(self, texts):
        tf = np.zeros((len(texts), len(self.vocab))) 

        for i, text in enumerate(texts):
            tokens = self._tokenize(text)
            n_tokens = len(tokens)

            if n_tokens == 0:
                continue

            for j, token in enumerate(tokens):
                tf[i, j] += (1 / n_tokens)
                
        return (tf * self.idf).T

    def save(self, path):
        np.savez(path, vocab=np.array(self.vocab), idf=self.idf, regex=self.regex)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        obj = cls(regex=str(data["regex"]))
        obj.vocab = data["vocab"].tolist()
        obj.idf = data["idf"]
        obj.index = {w: i for i, w in enumerate(obj.vocab)}

        return obj
