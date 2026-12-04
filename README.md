# Financial News Sentiment Analysis

Classify financial news, headlines, and tweets as **Bearish**, **Bullish**, or
**Neutral**. This repository preserves the existing PyTorch recurrent baselines
and adds local inference, a Colab FinBERT fine-tuning workflow, evaluation,
comparison reports, and a Streamlit interface. The model is an analysis aid,
not investment advice.

## Dataset and labels

The project uses Hugging Face's `zeroshot/twitter-financial-news-sentiment`
dataset and its official train/validation splits. Label IDs are `0 = Bearish`,
`1 = Bullish`, and `2 = Neutral`. The RNN baseline makes a stratified 90/10
train/development split inside official training. It fits vocabulary, class
weights, early stopping, and model selection from train/development only; the
official validation split is reserved for final reporting.

## Architecture

- `src/preprocess.py`, `src/data.py`: text cleaning, train-fitted vocabulary,
  dataset and loaders.
- `src/models.py`, `src/train_rnn.py`: bidirectional Simple RNN, LSTM and GRU.
- `src/inference.py`, `src/predict.py`: local model loading and prediction.
- `src/evaluate_bert.py`, `src/compare_models.py`: BERT validation and model
  comparison/report generation.
- `app/app.py`: Streamlit prediction interface.
- `notebooks/04_bert_finetuning_colab.ipynb`: Colab GPU fine-tuning workflow.
- `reports/requirement_gap_analysis.md`, `docs/architecture.md`: audit and
  workflow notes.

See [architecture documentation](docs/architecture.md) for the data flow.

## Setup

Use Python 3.10–3.12. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch installation can vary by CUDA version. If the pinned baseline runtime
is needed, install PyTorch 2.2.2 and NumPy 1.26.4 as specified in
`requirements.txt` before running the remaining install.

## Train the existing baseline models

```powershell
python -m src.train_rnn
```

This downloads the official dataset if needed, trains the three recurrent
variants, selects `best_model.pt` by development macro F1, and updates
`reports/metrics.json`. Training can use CUDA when available. Existing saved
checkpoints are included under `models/rnn/`.

## Fine-tune BERT in Google Colab

1. Open `notebooks/04_bert_finetuning_colab.ipynb` in Colab, select a GPU
   runtime, and run the cells in order.
2. Mount Drive when prompted. The notebook writes recovery checkpoints and a
   final model copy to `MyDrive/financial-sentiment-bert/`.
3. At the end, download `bert_artifacts.zip`. The ZIP contains model weights
   and configuration, tokenizer files, `label_mapping.json`, validation
   `metrics.json`, and plots.
4. Create `models/bert/` in the repository and extract the ZIP directly there.
   Confirm `models/bert/config.json` exists. This folder is git-ignored because
   model weights are large.

Colab training and BERT results are **pending execution**; no BERT metrics are
claimed in this repository.

## Inference

Baseline prediction:

```powershell
python -m src.predict "Company raises full-year revenue guidance after strong results" --model best
```

Choose `rnn`, `lstm`, or `gru` instead of `best`. After downloading BERT:

```powershell
python -m src.predict "Shares fall after the company cuts its outlook" --model bert
```

Python usage:

```python
from src.predict import predict
result = predict("Revenue beats expectations and shares rise", model="gru")
print(result["label"], result["probabilities"])
```

Empty input is rejected, recurrent inputs are truncated to the configured
length, and BERT uses tokenizer truncation. Missing BERT artifacts produce a
clear setup error. Local inference does not train models.

## Evaluation and comparison

The saved `reports/metrics.json` contains the existing official validation
results for each baseline: accuracy, macro F1, class-wise precision/recall/F1,
and confusion matrix. To evaluate downloaded BERT on that same split and build
reports:

```powershell
python -m src.evaluate_bert
python -m src.compare_models
python -m src.generate_pdf_report
```

To refresh the baseline comparison before BERT has been run, use the latter
two commands. The comparison marks BERT as pending rather than fabricating
scores. Reports and charts are saved under `reports/`. Inference latency is
returned by the prediction API; training time is included in BERT metrics.
Error-level predictions from BERT are stored in `reports/bert_predictions.jsonl`
after evaluation; there are no fabricated representative examples.

## Streamlit application

```powershell
streamlit run app/app.py
```

The app lists installed model artifacts, predicts a selected model, shows
confidence and three class probabilities, and displays validation class
distribution. It never trains on startup.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Tests cover preprocessing, label mapping, empty input and integration loading
of the included baseline checkpoints. BERT loading tests require downloaded
artifacts and are therefore performed after Colab.

## Actual baseline results

These are stored official-validation results, not newly generated by the
documentation workflow. GRU has the strongest validation macro F1 (0.7067),
while the LSTM remains the development-selected `best_model.pt` (dev macro F1
0.7255). This distinction preserves the original validation holdout.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Simple RNN | 0.7240 | 0.6228 |
| LSTM | 0.7781 | 0.6985 |
| GRU | 0.7881 | 0.7067 |
| FinBERT | Pending Colab execution | Pending Colab execution |

See `reports/project_status.md` and `reports/metrics.json` for class-level
baseline results. BERT comparison and its percentage-point improvement over
the strongest baseline will become available after artifact transfer and
evaluation.

The latest implementation and verification state is summarized in
[`reports/current_status.md`](reports/current_status.md); the earlier detailed
baseline report is historical.
