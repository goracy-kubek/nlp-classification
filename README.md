# Comment sentiment classification

Classifies Russian-language comments as positive, negative, neutral or junk. Seven models, from TF-IDF to BERT, can be compared and switched in a web interface.

**Contents:** [Quick start](#quick-start) · [Results](#results) · [Data preparation](#data-preparation) · [Models](#models) · [Architecture](#architecture) · [Managing model files](#managing-model-files)

## Quick start

**You need:**

- Docker with Docker Compose, and about 6 GB of memory available to Docker (mostly for the Triton server)
- `curl` and `unzip`
- free ports 8501 (frontend), 8000 (Triton) and 5432 (PostgreSQL)

Clone the repository, start Docker, and run this in the project folder:

```bash
./startup.sh
```

Then open http://localhost:8501/

The script:

1. creates `.env` from `.env.example` if there is none
2. downloads the models (about 2.6 GB) if any are missing
3. builds and starts all services, then waits until they respond

The first run takes several minutes, the next ones are much faster.

> **Note:** the default database password is `password`. Before the first run, copy `.env.example` to `.env` and change it there. `MODEL_TYPE` in the same file sets the model loaded on startup.

To stop everything (the comment history is kept):

```bash
docker compose down
```

## Results

Scores are weighted averages over the classes, sorted by F1.

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| **rubert-tiny2 + Optuna** | **0.8697** | – | – | **0.8679** |
| rubert-large | 0.8611 | 0.8573 | 0.8611 | 0.8570 |
| rubert-tiny2 | 0.8509 | 0.8493 | 0.8509 | 0.8498 |
| TF-IDF | 0.8248 | 0.8186 | 0.8248 | 0.8208 |
| fastText, `fasttext-ru-vectors` | 0.7522 | – | – | 0.7264 |
| Word2Vec, Navec | 0.7317 | – | – | 0.7120 |
| fastText, self-trained | 0.6850 | – | – | 0.6295 |
| Word2Vec, self-trained | 0.6596 | – | – | 0.6023 |

"–" means the metric was not recorded. `fasttext-ru-vectors` can't be selected in the interface.

### BERT speed: PyTorch and Triton

Median time of one request, in milliseconds. Lower is better.

| Model | Text | PyTorch | Triton | Faster |
| --- | --- | ---: | ---: | --- |
| rubert-tiny2 | short | **1.1** | 1.8 | PyTorch, by 0.7 ms |
| | medium | **2.0** | 3.1 | PyTorch, by 1.1 ms |
| | long | 17.3 | 19.2 | about equal |
| rubert-tiny2 + Optuna | short | **1.3** | 2.3 | PyTorch, by 1.0 ms |
| | medium | **2.6** | 4.8 | PyTorch, by 2.2 ms |
| | long | 21.4 | 22.2 | about equal |
| rubert-large | short | 101.8 | **29.6** | Triton, 3.4 times |
| | medium | 217.3 | **142.7** | Triton, 1.5 times |
| | long | 1145.5 | 1266.8 | about equal |

Short is 5–6 tokens, medium 54–58, long 512. Measured in Docker on an Apple Silicon Mac without a GPU, one request at a time, with `./test_bert_speed_pytorch.sh` and `./test_bert_speed.sh`.

**Conclusion**

- **Tiny models: PyTorch is slightly faster on short and medium texts.** The model itself needs only 1–4 ms, so the HTTP request to Triton, about 1 ms, is a noticeable part of the time.
- **rubert-large: Triton is clearly faster on short and medium texts.** HTTP is only 1–4% of the time here. PyTorch spends 86% of its time on matrix multiplication, and the ONNX Runtime inside Triton does this faster for short inputs, probably because it prepares the large weight matrices once, when the model is loaded.
- **Long texts: no real difference.** The calculation itself takes almost all the time, and both engines do it at a similar speed.
- **What to use:** rubert-tiny2 + Optuna has the best F1 and is many times faster than rubert-large, and for it both engines are fast enough. Triton is worth it for rubert-large.

## Data preparation

1. Emoji are replaced with their text description.
2. Text is converted to lower case, `ё` is replaced with `е`, and extra spaces are removed.
3. Duplicate comments are removed. Otherwise the same comment could get into both the train and test sets and inflate the metrics.
4. Labels are converted into numbers:

| Label | Id |
| --- | ---: |
| Негативная (negative) | 0 |
| Позитивная (positive) | 1 |
| Нейтральная (neutral) | 2 |
| Мусор (junk) | 3 |

5. The data is split into train (80%) and test (20%) sets with the same share of each label.

The backend cleans new comments for the TF-IDF, Word2Vec and fastText models with the same function, `normalize()` in `scripts/traning/preprocessing.py`.

## Models

### TF-IDF

Logistic regression on two sets of features combined:

- words
- character n-grams inside words (`char_wb`), up to 200,000 features

Both use logarithmic term frequency (`sublinear_tf`) and skip terms found in fewer than 2 comments (`min_df=2`). The other parameters were chosen with `GridSearchCV`.

### Word2Vec and fastText

Each comment is split into words and represented by the mean of its word vectors, followed by logistic regression. For both methods, self-trained vectors were compared with pretrained ones: Navec for Word2Vec and `fasttext-ru-vectors` for fastText.

### BERT

All BERT models are converted into ONNX and served by a Triton server.

| Model | Training loss | Validation loss |
| --- | ---: | ---: |
| rubert-tiny2, epoch 2 | 0.1996 | 0.2209 |
| rubert-large | 0.2088 | 0.2074 |
| rubert-tiny2 + Optuna, epoch 2 | 0.3684 | 0.5610 |

<details>
<summary>Hyperparameters found by Optuna</summary>

| Parameter | Value |
| --- | --- |
| `learning_rate` | 8.775309106799139e-05 |
| `weight_decay` | 0.004945647092848378 |
| `num_train_epochs` | 5 |
| `per_device_train_batch_size` | 4 |
| `per_device_eval_batch_size` | 4 |

Best value of the Optuna objective: 1.646218697384736

</details>

## Architecture

| Service | Role | Port on your computer |
| --- | --- | ---: |
| `frontend` | Streamlit web interface | 8501 |
| `backend` | FastAPI: runs the classic models, tokenizes text for BERT | – |
| `triton` | Triton server that runs the BERT models | 8000 |
| `postgres` | Stores the comment history | 5432 |

```text
├── startup.sh              start the whole project
├── zip_models.sh           pack all models
├── unzip_models.sh         download and unpack all models
├── test_bert_speed.sh      measure BERT response time in Triton
├── test_bert_speed_pytorch.sh  the same without Triton
├── docker-compose.yaml
├── notebooks/              experiments
├── scripts/
│   ├── backend/            API and classifiers
│   ├── frontend/           web interface
│   ├── traning/            data preparation and TF-IDF training
│   └── triton/             BERT models for Triton (not in git)
└── models/                 TF-IDF, Word2Vec and fastText models (not in git)
```

## Managing model files

| Command | What it does |
| --- | --- |
| `./unzip_models.sh` | Downloads all models from Google Drive and unpacks them, keeping existing files |
| `./unzip_models.sh --force` | Same, but overwrites existing files |
| `./unzip_models.sh --local` | Unpacks `zip_models/zip_models.zip` instead of downloading |
| `./zip_models.sh` | Packs all models into `zip_models/zip_models.zip` |

To publish changed models:

1. Run `./zip_models.sh`.
2. Replace the file on Google Drive with the new `zip_models/zip_models.zip`.
3. If the link changed, update `FILE_ID` in `unzip_models.sh`.
