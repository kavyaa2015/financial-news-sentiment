# Financial Tweet Sentiment Project — Status Report

**Report date:** 2026-12-04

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
- Current Hugging Face dataset-server split sizes:
  - Train: 9,543 tweets
  - Validation: 2,388 tweets
- The dataset card README currently lists 9,938 train and 2,486 validation
  rows, while its prose says 11,932 total. Those card values are stale and
  internally inconsistent (the split values sum to 12,424). The current
  dataset-server metadata reports 9,543 + 2,388 = 11,931 rows; these are the
  split lengths returned by the existing `load_dataset(...)` notebook run.
  The pipeline uses the returned splits and does not hardcode or resize them.
- Dataset label mapping from the dataset card and `src/config.py`:
  label 0 = Bearish, 1 = Bullish, 2 = Neutral.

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
- With the current train split, scikit-learn's 10% test-size rounding yields
  8,588 training rows and 955 development rows.
- The development split is used only for early stopping and dev macro-F1 monitoring.
- The official validation split is not used for gradient updates, early
  stopping, or model selection. Each trained architecture is evaluated on it
  once for final metrics. `best_model.pt` is selected exclusively by
  development macro F1.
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

## 7. Regenerated RNN validation metrics

The three models were retrained with the corrected development-only selection
logic. The official validation split was used for final per-architecture
evaluation, not to choose the selected checkpoint.

### Summary

| Model | Accuracy | Validation macro F1 | Dev macro F1 (selection) | Epochs run |
|---|---:|---:|---:|---:|
| LSTM | 0.7780569514 | 0.6985094647 | 0.7255 | 14 |
| GRU | 0.7881072027 | 0.7067484428 | 0.7240 | 13 |
| Simple RNN | 0.7240368509 | 0.6227629955 | 0.6555 | 12 |

Dev scores in the table are rounded to four decimals as printed by the training
run. The LSTM was selected because it had the highest dev macro F1; its
official-validation macro F1 is lower than the GRU's, as expected when the
validation set is not used for selection.

### Selected LSTM

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Bearish | 0.5232273839 | 0.6167146974 | 0.5661375661 |
| Bullish | 0.6702355460 | 0.6589473684 | 0.6645435244 |
| Neutral | 0.8802910053 | 0.8499361430 | 0.8648473034 |

LSTM confusion matrix, rows are true labels and columns are predicted labels:

```text
          Bearish  Bullish  Neutral
Bearish       214       51       82
Bullish        63      313       99
Neutral       132      103     1331
```

### GRU

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Bearish | 0.5838323353 | 0.5619596542 | 0.5726872247 |
| Bullish | 0.6455938697 | 0.7094736842 | 0.6760280843 |
| Neutral | 0.8812010444 | 0.8620689655 | 0.8715300194 |

GRU confusion matrix:

```text
          Bearish  Bullish  Neutral
Bearish       195       70       82
Bullish        38      337      100
Neutral       101      115     1350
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
- `models/rnn/best_model.pt` — LSTM checkpoint selected by development macro F1
- `models/rnn/vocab.json` — fitted 90%-train-only vocabulary
- `reports/metrics.json` — regenerated official-validation metrics
- `reports/figures/class_distribution.png` — train versus validation class chart
- `notebooks/01_eda_rnn.ipynb` — executed EDA notebook

## 10. Current project structure

- `src/` — local data, preprocessing, model, training, and evaluation modules
- `notebooks/01_eda_rnn.ipynb` — existing EDA notebook
- `models/rnn/` — three variant checkpoints, selected checkpoint, vocabulary
- `reports/metrics.json` — validation metrics
- `reports/figures/class_distribution.png` — class distribution chart
- `reports/project_status.md` — this report
- `requirements.txt` — local RNN/EDA direct dependencies
- `README.md` and `.gitignore`

`models/bert/` is ignored for future downloaded BERT artifacts. There is not
yet a BERT notebook/model, model-comparison report, or `app/` implementation.
No empty or dummy model artifacts were added.

## 11. Verification

- Training and validation completed under Python 3.11.9, PyTorch 2.2.2+cpu,
  NumPy 1.26.4, PyArrow 16.1.0, Datasets 2.21.0, scikit-learn 1.5.2, and
  Matplotlib 3.8.4. `pip check` reported no broken requirements.
- The complete pipeline was run in a staging directory. Existing checkpoints
  and metrics were preserved until the new artifacts passed validation, then
  the regenerated files were copied into the project.
- Every checkpoint loads strictly into its matching architecture, and all four
  checkpoints (`rnn_best.pt`, `lstm_best.pt`, `gru_best.pt`, and
  `best_model.pt`) produced finite three-class logits in an inference smoke
  test.
- `best_model.pt` is byte-identical to `lstm_best.pt`, matching the highest
  development macro F1 from the run.
- Accuracy, macro F1, per-class precision/recall/F1, and confusion matrices in
  `reports/metrics.json` were recomputed from each matrix and matched. All
  three matrices total 2,388 rows with validation class supports 347/475/1,566.
- Seeds are reset for Python, NumPy, and PyTorch before each model run. CUDA
  deterministic-kernel settings are not enabled, so bitwise reproducibility
  across devices/versions is not guaranteed.

## 12. Remaining work

- Create the future `04_bert_finetuning_colab.ipynb` for Colab GPU fine-tuning,
  with model, tokenizer, and validation-metric export to Google Drive and a
  documented download path under `models/bert/`.
- Add BERT comparison and local inference only after that model is trained and
  available. Streamlit development remains out of scope.

Current selected recurrent model:

- **Model:** LSTM, selected using development macro F1 (`0.7255`)
- **Official-validation accuracy:** 0.7781
- **Official-validation macro F1:** 0.6985
- **Checkpoint:** `models/rnn/best_model.pt`
