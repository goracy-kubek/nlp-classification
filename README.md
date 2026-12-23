# 1. Data preparation

Outside the default lowering and removing extra spaces from texts, all emoji were transformed into theirs text representation.
Although, there are may similar comments which could get into the train and test sets and make the metrics be higher.
So they were removed
Lables were converted into numbers

# 2.Models

## TF-IDF

Using GridSearchCV there are params were chosen:

For vectorizers were used two types of tokens:

1. Word
2. char_wb with 200k features in the dictionary

Both with subliner with log scaling and frequancy with count 2.

Score:

- Accuracy score: 0.8247843849296413
- Precision score: 0.818612216831517
- Recall score: 0.8247843849296413
- F1 weighted score: 0.8207908307866882

## Word2Vec:

All vectorizers were here with simple word by word tokenization and all sentences combined by the mean of its word vectors

### Score for self-trained: 
- Accuracy: 0.6595551520653654
- F1 (weighted): 0.6022851890040674

### Score for navec:
- Accuracy: 0.7317294598275079
- F1 (weighted): 0.7119723466925125

## FastText:

Same setting as in the Word2Vec

### Score for self-trained
- Accuracy: 0.6849750340444848
- F1 (weighted): 0.6295478456769865

### Score for fasttext-ru-vectors
- Accuracy: 0.752156150703586
- F1 (weighted): 0.726352472262377

## BERT

### rubert-tiny epoch-2

- Training Loss:	0.199600
- Validation Loss:	0.220853
- Accuracy:	0.850885
- Precision:	0.849254
- Recall:	0.850885
- F1 Score:	0.849770

### rubert-large
- Training Loss	0.2088
- Validation Loss	0.2074
- Accuracy	0.8611
- Precision	0.8573
- Recall	0.8611
- F1 Score	0.8570

### rubert-tiny epoch 2 + optuna

Лучший F1: 1.646218697384736
{
    'per_device_train_batch_size': 4,
    'per_device_eval_batch_size': 4,
    'num_train_epochs': 5,
    'learning_rate': 8.775309106799139e-05,
    'weight_decay': 0.004945647092848378
}

- Training Loss	0.368400
- Validation Loss	0.560979
- Accuracy	0.869723
- F1 Score	0.867899