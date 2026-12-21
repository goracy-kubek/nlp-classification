import pandas as pd
import matplotlib.pyplot as plt
import emoji
from sklearn.model_selection import train_test_split
from pathlib import Path
from scripts.backend.constants import DATA_RAW, DATA_OUT, TEXT2ID, ID2TEXT

TEXT, LABEL = "Комментарии", "Эмоциональная окраска"

df_as = pd.read_csv(DATA_RAW / "data_raw.xlsx - AS.csv", usecols=[TEXT, LABEL])
df_gp = pd.read_csv(DATA_RAW / "data_raw.xlsx - GP.csv", usecols=[TEXT, LABEL])
df_ux = pd.read_csv(DATA_RAW / "data_raw.xlsx - UX.csv", usecols=[TEXT, LABEL])

df = pd.concat([df_as, df_gp, df_ux], ignore_index=True)\
    .rename(columns={TEXT: "text", LABEL: "label"})


df.label = df.label.str.lower().map(TEXT2ID)

df.text = (df.text
    .map(lambda s: emoji.demojize(s, delimiters=(" ", " "), language="ru"))
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.replace('ё', 'е')
    .str.strip())

df.text = df[df.text.str.len() > 0].text
df = df.drop_duplicates(subset="text")
df = df.dropna()

X = df.text
y = df.label

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y, shuffle=True)

pd.concat([X_train, y_train], axis=1).to_csv(DATA_OUT / 'train.csv')
pd.concat([X_test, y_test], axis=1).to_csv(DATA_OUT / 'test.csv')