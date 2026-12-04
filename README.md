# Financial News Sentiment Analysis

This project currently contains a local PyTorch pipeline for classifying
financial tweets as Bearish, Bullish, or Neutral. It includes bidirectional
Simple RNN, LSTM, and GRU models, saved checkpoints, and validation metrics.

## Setup

From the project root, install the local RNN and EDA dependencies:

```powershell
python -m pip install -r requirements.txt
```

Use Python 3.10-3.12 with the pinned PyTorch version.

Run the EDA notebook from the project root:

```powershell
jupyter notebook notebooks/01_eda_rnn.ipynb
```

The notebook loads `zeroshot/twitter-financial-news-sentiment` from Hugging
Face and locates the project root relative to the current working directory.
The current dataset-server reports 9,543 training and 2,388 validation rows.
The dataset card contains older, inconsistent split totals; see
[`reports/project_status.md`](reports/project_status.md) for details.

## Existing artifacts

- RNN checkpoints and vocabulary: `models/rnn/`
- Validation metrics: `reports/metrics.json`
- EDA plot: `reports/figures/class_distribution.png`

The current aggregate checkpoint is an LSTM selected using development macro
F1 (0.7255); official validation is reserved for final evaluation. The selected
LSTM's validation accuracy is 0.7781 and macro F1 is 0.6985. See
[`reports/project_status.md`](reports/project_status.md) for per-class metrics
and confusion matrices for all three regenerated baselines.

The Colab BERT fine-tuning notebook, BERT artifacts, model-comparison report,
and Streamlit application are future work and are not implemented in this
phase.
