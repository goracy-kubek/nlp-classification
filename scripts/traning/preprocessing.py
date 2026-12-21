"""Text cleaning shared by training and the backend.

normalize() is imported by scripts/backend/model.py, so this module must stay cheap to import:
heavy libraries are imported inside main(), and the data pipeline runs only as a script:

    python -m scripts.traning.preprocessing   # from the project root
"""
import re

import emoji

TEXT, LABEL = "Комментарии", "Эмоциональная окраска"


def normalize(text: str) -> str:
    """Clean one text: emoji -> words, lower case, ё -> е, collapse whitespace."""
    text = emoji.demojize(text, delimiters=(" ", " "), language="ru")
    text = text.lower().replace("ё", "е")
    return re.sub(r"\s+", " ", text).strip()


def main():
    import pandas as pd
    from sklearn.model_selection import train_test_split

    from scripts.backend.constants import DATA_OUT, DATA_RAW, TEXT2ID

    df = pd.concat(
        [pd.read_csv(DATA_RAW / f"data_raw.xlsx - {name}.csv", usecols=[TEXT, LABEL]) for name in ("AS", "GP", "UX")],
        ignore_index=True,
    ).rename(columns={TEXT: "text", LABEL: "label"})

    df.label = df.label.str.strip().str.capitalize().map(TEXT2ID)
    df = df.dropna(subset=["text", "label"])

    df.text = df.text.astype(str).apply(normalize)
    df = df[df.text.str.len() > 0].drop_duplicates(subset="text")
    df.label = df.label.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        df.text, df.label, test_size=0.2, random_state=42, stratify=df.label, shuffle=True
    )

    pd.concat([X_train, y_train], axis=1).to_csv(DATA_OUT / "train.csv")
    pd.concat([X_test, y_test], axis=1).to_csv(DATA_OUT / "test.csv")


if __name__ == "__main__":
    main()
