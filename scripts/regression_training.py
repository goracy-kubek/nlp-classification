import pandas as pd
from tf_idf import TfIdf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

Train = pd.read_csv('../data/output/train.csv')
Test = pd.read_csv('../data/output/test.csv')

t = TfIdf()

train_tfidf = t.fit_transform(Train.text)
test_tfidf = t.transform(Test.text)

lr = LogisticRegression()

lr.fit(train_tfidf, Train.label)

y_predicted = lr.predict(test_tfidf)

y_test = Test.label

print("Accuracy score:", accuracy_score(y_test, y_predicted))
print("Precision score:", precision_score(y_test, y_predicted, average="weighted"))
print("Recall score:", recall_score(y_test, y_predicted, average="weighted"))
print("F1 score:", f1_score(y_test, y_predicted, average="weighted"))