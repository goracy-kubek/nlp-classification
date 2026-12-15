import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TEXT, LABEL = "Комментарии", "Эмоциональная окраска"

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "output"

TEXT2ID = {
    'позитивная': 1,
    'негативная': 0,
    'нейтральная': 2,
    'мусор': 3
}

ID2TEXT = {value: key for key, value in TEXT2ID.items()}

df_as = pd.read_csv(RAW / "data_raw.xlsx - AS.csv", usecols=[TEXT, LABEL])
df_gp = pd.read_csv(RAW / "data_raw.xlsx - GP.csv", usecols=[TEXT, LABEL])
df_ux = pd.read_csv(RAW / "data_raw.xlsx - UX.csv", usecols=[TEXT, LABEL])

df = pd.concat([df_as, df_gp, df_ux], ignore_index=True)\
    .rename(columns={TEXT: "text", LABEL: "label"})

df.text = (df.text.astype("string")
            .str.replace("\xa0", " ")
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
            .str.lower())
df.text = df[df.text.str.len() > 0].text
df.label = df.label.str.lower()
df.label = df.label.map(TEXT2ID)
df = df.dropna()

X = df.text
y = df.label

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y, shuffle=True)

pd.concat([X_train, y_train], axis=1).to_csv(OUT / 'train.csv')
pd.concat([X_test, y_test], axis=1).to_csv(OUT / 'test.csv')