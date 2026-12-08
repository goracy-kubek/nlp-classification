import re
import numpy as np
from scipy.sparse import csr_matrix, diags
from sklearn.preprocessing import normalize

sentd = [
    "The car is driven on the road",
    "The truck is driven on the highway"
]

class TfIdf:
    def __init__(self, regex = r'\b\w+\b'):
        self.regex = regex

    def _tokenize(self, text):
        if not isinstance(text, str):
            return []
        return re.findall(self.regex, text.lower())

    def fit(self, texts):
        merge_dict = {}

        for text in texts:
            for word in set(self._tokenize(text)):
                merge_dict[word] = merge_dict.get(word, 0) + 1

        N = len(texts)
        
        self.index = {}
        self.idf = np.zeros(len(merge_dict))

        for i, (key, value) in enumerate(sorted(merge_dict.items())):
            self.index[key] = i
            self.idf[i] = (0 if value == 0 else np.log10(N / value))

        return self

    def fit_transform(self, texts):
        return self.fit(texts).transform(texts)

    def transform(self, texts):
        cols, rows, vals = [], [], []

        for i, text in enumerate(texts):
            tokens = self._tokenize(text)
            n_tokens = len(tokens)
            merge_dict = {}

            for token in tokens:
                j = self.index.get(token)
                if j is not None:
                    merge_dict[j] = merge_dict.get(j, 0) + (1 / n_tokens)

            for j, val in merge_dict.items():
                cols.append(j)
                rows.append(i)
                vals.append(val)
                
        tf = csr_matrix((vals, (rows, cols)), shape=(len(texts), len(self.index)))

        return normalize(tf @ diags(self.idf))

    def save(self, path):
        np.savez(path, index=np.array(self.index), idf=self.idf, regex=self.regex)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        obj = cls(regex=str(data["regex"]))
        obj.idf = data["idf"]
        obj.index = data["index"]

        return obj
