import pandas as pd
import logging
from tf_idf import TfIdf
import pickle

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from constants import DATA_OUT, MODELS

Train = pd.read_csv(DATA_OUT / 'train.csv')
Test = pd.read_csv(DATA_OUT / 'test.csv')

pipeline = Pipeline([
    ("features", FeatureUnion([
        ("word", TfidfVectorizer(min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", min_df=2, sublinear_tf=True, max_features=200_000)),
    ])),
    ("clf", LogisticRegression(max_iter=1000)),
], memory="cache")  

param_grid = {
    "features__word__ngram_range": [(1, 1), (1, 2)],
    "features__char__ngram_range": [(1, 1), (1, 2), (2, 5), (1, 6)],
    "clf__C": [0.01, 0.1, 1, 4, 10],
    'clf__solver': ['liblinear', 'lbfgs']
}

grid = GridSearchCV(pipeline, param_grid, cv=10, scoring="f1_weighted", n_jobs=-1)

grid.fit(Train.text, Train.label)
y_predicted = grid.predict(Test.text)

print("Accuracy score:", accuracy_score(Test.label, y_predicted))
print("Precision score:", precision_score(Test.label, y_predicted, average="weighted"))
print("Recall score:", recall_score(Test.label, y_predicted, average="weighted"))

f1 = f1_score(Test.label, y_predicted, average="weighted")
print("F1 score:", f1)
print("\n\n")

if f1 > 0.83:
    best_model = grid.best_estimator_

    with open(MODELS / 'logistic_regression/model_pipeline.pkl', 'wb') as f:
        pickle.dump(best_model, f)

else:
    logging.info("Something gone wrong, f1 score is too small")

