# Requirement to file gap analysis

Audit of the repository before completion work.

| Requirement | Existing state | Work added / remaining |
|---|---|---|
| RNN/LSTM/GRU baseline | `src/{models,preprocess,data,train_rnn,evaluate}.py`, saved checkpoints and metrics exist. Vocabulary is fitted on training-only and dev split drives early stopping. | Preserved; CLI inference and artifact paths made reusable. |
| Baseline metrics | `reports/metrics.json` has accuracy, macro F1, per-class metrics and confusion matrices for all variants. | Comparison tooling consumes these actual results. |
| BERT Colab fine-tuning | `notebooks/04_bert_finetuning_colab.ipynb` was a 63-byte placeholder. | Replaced with executable GPU/Drive recovery, early stopping, plots, metrics and ZIP export. Requires Colab execution. |
| Local BERT inference/evaluation | No modules or model artifacts. | Added optional Transformers-based inference and official-validation evaluator. Artifacts/results remain pending Colab. |
| Model comparison | `reports/model_comparison.json` was empty. | Added report generator and pending status when BERT is absent. |
| Streamlit app | `app/app.py` was empty. | Added prediction UI, confidence/probabilities, class distribution, model selection and graceful missing-artifact handling. |
| CLI inference | Missing. | Added `python -m src.predict` for RNN/LSTM/GRU/BERT. |
| Tests and documentation | No test suite; README described future work. | Added focused unit/integration tests and complete workflow docs. |
| Two-page PDF and architecture docs | Missing. | Added generated PDF/report script and architecture documentation. |

The nested `financial-news-sentiment-main/.venv` directory is an existing local environment and is excluded from project inventory and edits. Existing checkpoints, vocabulary, metrics and EDA notebook were preserved.
