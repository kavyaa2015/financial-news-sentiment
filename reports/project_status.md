# Financial Tweet Sentiment Project — Status Report

**Report date:** 2026-11-21

## 1. Project objective

Build a PyTorch 3-class financial tweet sentiment classifier using only the recurrent-network portion of the project. The sentiment labels are defined once in `src/config.py`:

| Label ID | Label |
|---:|---|
| 0 | Bearish |
| 1 | Bullish |
| 2 | Neutral |

The main evaluation target is macro F1 because the dataset is imbalanced.

## 2. Dataset

Dataset used:

- Hugging Face dataset: `zeroshot/twitter-financial-news-sentiment`
- Official real split sizes:
  - Train: 9,543 tweets
  - Validation: 2,388 tweets

Class distribution:

| Split | Bearish | Bullish | Neutral |
|---|---:|---:|---:|
| Train | 1,442 (15.11%) | 1,923 (20.15%) | 6,178 (64.74%) |
| Validation | 347 (14.53%) | 475 (19.89%) | 1,566 (65.58%) |

EDA findings:

- Train tweet token statistics: mean 12.18, median 11.00, 95th percentile 21.00.
- Validation tweet token statistics: mean 12.32, median 12.00, 95th percentile 21.00.
- `MAX_LEN` is set to 50, within the requested 40–50 range.
- The class-distribution chart is saved at `reports/figures/class_distribution.png`.
- The executed EDA notebook is `notebooks/01_eda_rnn.ipynb`.

## 3. Leakage and split handling

The project separates data responsibilities to prevent leakage:

- The official train split is split into a stratified 90% training portion and 10% development portion using `SEED=42`.
- The development split is used only for early stopping and dev macro-F1 monitoring.
- The official validation split is never used during training or early stopping.
- The vocabulary is built only from the 90% training portion with `min_freq=2`.
- Class weights are calculated only from labels in the 90% training portion.
- EDA statistics are calculated from the observed data splits and are not hardcoded into the data-loading code.

## 4. Implemented preprocessing

`src/preprocess.py` provides:

- URL removal.
- `@mention` removal.
- Removal of only the `#` symbol while retaining hashtag words.
- Whitespace collapse and lowercasing.
- Preservation of `$TICKERS`, numbers, percentages, and stopwords.
- Sentiment-bearing negations such as `not`, `no`, and `down` are retained.

Verified cleaning examples:

```text
Buy $AAPL now! https://example.com @market_news
-> buy $aapl now!

No growth for $TSLA after weak guidance
-> no growth for $tsla after weak guidance

$MSFT reports 20% revenue growth #earnings
-> $msft reports 20% revenue growth earnings

The stock is down, but not all losses are bad @trader
-> the stock is down, but not all losses are bad

https://news.com $NVDA announces #AI chip; visit @wire
-> $nvda announces ai chip; visit
```

Vocabulary behavior:

- `<PAD>` is assigned ID 0.
- `<UNK>` is assigned ID 1.
- Minimum token frequency is 2.
- `encode()` truncates or pads sequences to `MAX_LEN`.
- `vocab.json` is saved at `models/rnn/vocab.json`.
- `TweetDataset` returns `(input_ids, length, label)`.
- `make_loader()` uses batch size 64.

## 5. Model architecture

`src/models.py` implements the reusable `RNNClassifier` for `rnn`, `lstm`, and `gru` variants.

Architecture:

1. `nn.Embedding(vocab_size, 128, padding_idx=0)`
2. Embedding dropout with probability 0.4
3. One bidirectional recurrent layer
4. Packed padded sequences with `pack_padded_sequence(..., enforce_sorted=False)`
5. Concatenation of the forward and backward final hidden states
   - LSTM uses `h_n`, not `c_n`
6. Output dropout with probability 0.4
7. Linear layer from `hidden * 2` to 3 output logits

The recurrent architecture is bidirectional and single-layer for all three variants.

## 6. Training configuration

`src/train_rnn.py` uses the following identical settings:

- Optimizer: Adam
- Learning rate: `1e-3`
- Batch size: 64
- Maximum epochs: 15
- Gradient clipping: maximum norm 1.0
- Early-stopping metric: development macro F1
- Early-stopping patience: 3 epochs
- Best state restoration after early stopping
- Weighted `CrossEntropyLoss`
- Seeds reset to 42 for every variant
- Training order: LSTM, GRU, Simple RNN
- Device: CUDA if available, otherwise CPU

The weighted class-loss values are calculated from the 90% training portion only.

## 7. Final validation metrics

All metrics below come from the official validation split only.

### Summary

| Model | Accuracy | Macro F1 | Epochs run |
|---|---:|---:|---:|
| LSTM | 0.7780569514 | 0.6985094647 | 14 |
| GRU | 0.7881072027 | 0.7067484428 | 13 |
| Simple RNN | 0.7240368509 | 0.6227629955 | 12 |

### GRU — selected best model

The GRU achieved the highest official-validation macro F1 (`0.7067484428`) and its weights were copied to `models/rnn/best_model.pt`.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Bearish | 0.5838323353 | 0.5619596542 | 0.5726872247 |
| Bullish | 0.6455938697 | 0.7094736842 | 0.6760280843 |
| Neutral | 0.8812010444 | 0.8620689655 | 0.8715300194 |

GRU confusion matrix, rows are true labels and columns are predicted labels:

```text
          Bearish  Bullish  Neutral
Bearish       195       70       82
Bullish        38      337      100
Neutral       101      115     1350
```

### LSTM

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Bearish | 0.5232273839 | 0.6167146974 | 0.5661375661 |
| Bullish | 0.6702355460 | 0.6589473684 | 0.6645435244 |
| Neutral | 0.8802910053 | 0.8499361430 | 0.8648473034 |

LSTM confusion matrix:

```text
          Bearish  Bullish  Neutral
Bearish       214       51       82
Bullish        63      313       99
Neutral       132      103     1331
```

### Simple RNN

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Bearish | 0.4555873926 | 0.4582132565 | 0.4568965517 |
| Bullish | 0.5224913495 | 0.6357894737 | 0.5735992403 |
| Neutral | 0.8678986995 | 0.8097062580 | 0.8377931946 |

Simple RNN confusion matrix:

```text
          Bearish  Bullish  Neutral
Bearish       159      104       84
Bullish        64      302      109
Neutral       126      172     1268
```

## 8. Evaluation implementation

`src/evaluate.py` centralizes validation metrics:

- Accuracy
- Macro F1
- Per-class precision
- Per-class recall
- Per-class F1
- 3×3 confusion matrix

It uses the label names from `src/config.py` for named per-class output.

## 9. Saved artifacts

Created model and report artifacts:

- `models/rnn/lstm_best.pt` — LSTM checkpoint
- `models/rnn/gru_best.pt` — GRU checkpoint
- `models/rnn/rnn_best.pt` — Simple RNN checkpoint
- `models/rnn/best_model.pt` — copy of the highest-macro-F1 checkpoint (GRU)
- `models/rnn/vocab.json` — fitted 90%-train-only vocabulary
- `reports/metrics.json` — all validation metrics
- `reports/figures/class_distribution.png` — train versus validation class chart
- `notebooks/01_eda_rnn.ipynb` — executed EDA notebook

## 10. Source and project files

- `README.md`
- `.gitignore`
- `src/__init__.py`
- `src/config.py`
- `src/data.py`
- `src/preprocess.py`
- `src/models.py`
- `src/evaluate.py`
- `src/train_rnn.py`
- `notebooks/01_eda_rnn.ipynb`
- `app/` — intentionally empty

No BERT files, prediction API, Streamlit application, tests, hyperparameter sweeps, GloVe, requirements file, or extra services were created.

## 11. Environment and verification

Verified compatible package versions:

- NumPy `1.26.4`
- PyTorch `2.2.2`
- Pandas `2.2.3`
- SciPy `1.12.0`
- PyArrow `16.1.0`
- Datasets `2.21.0`
- scikit-learn `1.5.2`
- Matplotlib `3.8.4`

`venv/bin/python -m pip check` reports no broken requirements.

The EDA notebook has been executed successfully. All source modules compile successfully. The five required cleaning examples produce the expected URL, mention, hashtag, ticker, and stopword behavior. The complete training script has been run successfully as `python -m src.train_rnn`.

## 12. Handoff summary

Completed so far:

- Dataset loading and real-split reporting
- Stratified 90/10 train/development split
- Train-only vocabulary construction
- Complete text preprocessing
- Reusable bidirectional LSTM, GRU, and Simple RNN models
- Weighted, reproducible training with dev macro-F1 early stopping
- Official-validation-only final reporting
- Saved checkpoints for all variants and the best overall checkpoint
- Saved metrics and EDA chart

Current best result:

- **GRU**
- **Accuracy:** 0.7881
- **Macro F1:** 0.7067
- **Best model path:** `models/rnn/best_model.pt`
