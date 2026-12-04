# Architecture and workflow

```text
Hugging Face official train split
  └─ stratified 90/10 train/dev split ─ train-only vocabulary ─ RNN/LSTM/GRU
       └─ early stopping and model choice on dev macro F1
Official validation split ─ final baseline metrics / optional BERT evaluation

Colab: pretrained FinBERT ─ fine-tune on train ─ validate ─ checkpoint + tokenizer + metrics ZIP
Local: src.inference ─ CLI / Streamlit ─ label probabilities
Reports: src.compare_models ─ JSON + charts (BERT pending until artifacts/metrics arrive)
```

Baseline preprocessing is centralized in `src/preprocess.py`; label names and
paths live in `src/config.py`. BERT uses the pretrained tokenizer unchanged.
No model training runs at application startup. Dataset access requires network
connectivity the first time `datasets` downloads the official splits.
