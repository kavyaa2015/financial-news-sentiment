"""Streamlit interface for trained local sentiment models."""

import json
from pathlib import Path

import streamlit as st

from src.config import ID2LABEL, PROJECT_ROOT
from src.inference import load_predictor

st.set_page_config(page_title="Financial News Sentiment", page_icon="📈")
st.title("Financial News Sentiment")
st.write("Classify a financial headline, tweet, or paragraph with a locally saved model.")
available = [name for name, artifact in [("RNN", "rnn_best.pt"), ("LSTM", "lstm_best.pt"), ("GRU", "gru_best.pt")] if (PROJECT_ROOT / "models/rnn" / artifact).exists()]
if (PROJECT_ROOT / "models/bert/config.json").exists():
    available.append("BERT")
if not available:
    st.error("No trained model artifacts are available. See README for setup.")
    st.stop()
model = st.selectbox("Model", available)
text = st.text_area("Financial text", placeholder="Example: Company raises revenue guidance after strong quarterly results.")
metrics_file = PROJECT_ROOT / "reports/metrics.json"
if metrics_file.exists():
    try:
        dataset = json.loads(metrics_file.read_text(encoding="utf-8"))
        confusion = next(iter(dataset.values())).get("confusion_matrix", [])
        supports = [sum(row) for row in confusion]
        if supports:
            st.subheader("Validation class distribution")
            st.bar_chart({ID2LABEL[i]: supports[i] for i in range(min(3, len(supports)))})
    except (ValueError, KeyError, StopIteration):
        st.info("Validation class distribution is unavailable.")
if st.button("Predict", type="primary"):
    if not text.strip():
        st.warning("Enter some financial text first.")
    else:
        try:
            predictor = load_predictor("bert" if model == "BERT" else model.lower())
            result = predictor.predict(text)
            st.subheader(result["label"])
            st.metric("Confidence", f"{max(result['probabilities'].values()):.1%}")
            st.bar_chart({"Probability": result["probabilities"]})
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            st.error(str(error))
