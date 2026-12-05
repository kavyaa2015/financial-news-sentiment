# Financial News Sentiment Analysis

Classify financial news, headlines, and tweets as **Bearish**, **Bullish**, or
**Neutral** with trained Simple RNN, LSTM, GRU, and FinBERT models. The project
includes training code for the recurrent baselines, saved model artifacts,
Colab fine-tuning workflow, local inference and evaluation, a Streamlit app,
and generated comparison reports. Predictions are an analysis aid, not
investment advice.

## Current results

All four models have been evaluated on the official Hugging Face validation
split. FinBERT is the strongest model by macro F1, improving by **14.39
percentage points** over the strongest recurrent baseline (GRU).

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Simple RNN | 0.7240 | 0.6228 |
| LSTM | 0.7781 | 0.6985 |
| GRU | 0.7881 | 0.7067 |
| FinBERT | **0.8853** | **0.8507** |

FinBERT per-class validation results:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Bearish | 0.7877 | 0.8127 | 0.8000 |
| Bullish | 0.8423 | 0.8211 | 0.8316 |
| Neutral | 0.9202 | 0.9208 | 0.9205 |

The saved FinBERT validation run reports 374.30 seconds of training time and
0.222 seconds mean inference time per validation example in the local
evaluation run. Baseline training timings were not recorded. The RNN
`best_model.pt` remains the LSTM chosen by development macro F1 (0.7255); it is
not selected by comparing official validation scores.

Detailed metrics, per-model confusion matrices, representative BERT errors,
and timings are in `reports/model_comparison.json`,
`reports/bert_predictions.jsonl`, and `reports/bert_metrics.json`. The two-page
PDF is `reports/model_comparison.pdf`; figures are under `reports/figures/`.

## Dataset and labels

The project uses Hugging Face's `zeroshot/twitter-financial-news-sentiment`
dataset and its official train/validation splits. Label IDs are `0 = Bearish`,
`1 = Bullish`, and `2 = Neutral`. The RNN baseline makes a stratified 90/10
train/development split inside the official training set. Vocabulary and class
weights are fitted from the training portion; early stopping and checkpoint
selection use development data. The official validation split is reserved for
final evaluation.

## Project structure

- `src/preprocess.py`, `src/data.py`: shared baseline preprocessing, vocabulary,
  dataset loading, and loaders.
- `src/models.py`, `src/train_rnn.py`: bidirectional Simple RNN, LSTM, and GRU.
- `src/inference.py`, `src/predict.py`: reusable prediction API and CLI for all
  saved models.
- `src/evaluate_bert.py`: evaluates local BERT artifacts on official
  validation and saves metrics and per-example predictions.
- `src/compare_models.py`, `src/generate_pdf_report.py`: comparison JSON,
  charts, and two-page PDF generation.
- `app/app.py`: Streamlit inference app; it does not train models on startup.
- `notebooks/04_bert_finetuning_colab.ipynb`: reproducible Colab GPU training
  and artifact export workflow.
- `reports/`: saved validation results, predictions, comparison outputs, and
  project status.

The source modules above follow the training, evaluation, and inference flow
directly; generated outputs and their metrics are documented in `reports/`.

## Setup

Use Python 3.10–3.12. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The recurrent checkpoints and FinBERT artifacts are already included in this
working copy. PyTorch installation can vary by CUDA version; the project
requirements specify the tested baseline version. CPU inference is supported.

## Use a trained model

Predict with the selected baseline checkpoint:

```powershell
python -m src.predict "Company raises full-year revenue guidance after strong results" --model best
```

Select a specific model with `rnn`, `lstm`, `gru`, or `bert`:

```powershell
python -m src.predict "Shares fall after the company cuts its outlook" --model bert
```

The Python API returns the predicted label, probabilities for all available
classes, and inference latency:

```python
from src.predict import predict

result = predict("Revenue beats expectations and shares rise", model="bert")
print(result["label"])
print(result["probabilities"])
```

Empty input is rejected. Baseline text is cleaned and truncated to the
configured sequence length; BERT tokenization truncates long text. Missing
model files produce a clear error.

## Streamlit application

Launch the app from the repository root:

```powershell
streamlit run app/app.py
```

Choose among installed models, enter financial text, and view the predicted
class, confidence, class probabilities, probability chart, and validation
class distribution.

## Reproduce or refresh model training

The saved model artifacts are ready for inference; local startup does not
retrain them. To retrain the recurrent models and refresh their metrics:

```powershell
python -m src.train_rnn
```

To reproduce or fine-tune FinBERT, open
`notebooks/04_bert_finetuning_colab.ipynb` in Google Colab, choose a GPU
runtime, and run its cells. The notebook mounts Drive, stores recovery
checkpoints under `MyDrive/financial-sentiment-bert/`, evaluates the official
validation split, and downloads `bert_artifacts.zip` containing model,
tokenizer, label mapping, metrics, and plots. Extract the ZIP into
`models/bert/` (the expected config is `models/bert/config.json`). This working
copy already has those exported artifacts; downloading them again is only
needed when setting up another clone or replacing the model.

After replacing or retraining BERT, run:

```powershell
python -m src.evaluate_bert
python -m src.compare_models
python -m src.generate_pdf_report
```

These commands refresh official-validation BERT metrics and predictions,
comparison JSON and charts, and the PDF report. They do not train BERT locally.

## Tests

Run the unit and artifact integration tests with:

```powershell
python -m unittest discover -s tests -v
```

The tests cover preprocessing, label mapping, empty and long inputs, missing
BERT artifacts, and loading/predicting with all included baseline checkpoints.

## Validation confusion matrices

Rows are true classes and columns are predicted classes, ordered Bearish,
Bullish, Neutral.

**FinBERT**

```text
[[282, 11, 54],
 [ 14,390, 71],
 [ 62, 62,1442]]
```

Baseline matrices and all unrounded metrics are in `reports/metrics.json`;
FinBERT metrics are in `reports/bert_metrics.json` and the unified comparison
is in `reports/model_comparison.json`.
