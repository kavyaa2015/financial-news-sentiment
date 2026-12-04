"""Reusable inference helpers for local recurrent and fine-tuned BERT models."""

import json
import time
from pathlib import Path

import torch

from src.config import ID2LABEL, MAX_LEN, MODELS_DIR
from src.models import RNNClassifier
from src.preprocess import Vocabulary, clean_text


class BaselinePredictor:
    """Load one saved recurrent checkpoint and predict raw financial text."""

    def __init__(self, model_name="best", model_dir=MODELS_DIR, device=None):
        self.model_dir = Path(model_dir)
        self.model_name = model_name.lower()
        variant = "lstm" if self.model_name == "best" else self.model_name
        if variant not in {"rnn", "lstm", "gru"}:
            raise ValueError("model_name must be best, rnn, lstm, or gru")
        checkpoint = self.model_dir / ("best_model.pt" if self.model_name == "best" else f"{variant}_best.pt")
        vocab_path = self.model_dir / "vocab.json"
        missing = [str(path) for path in (checkpoint, vocab_path) if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing baseline artifacts: " + ", ".join(missing))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.vocabulary = Vocabulary.load(vocab_path)
        self.model = RNNClassifier(len(self.vocabulary), variant)
        state = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    def predict(self, text):
        """Return label, probabilities and elapsed inference seconds."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")
        encoded = self.vocabulary.encode(text, MAX_LEN).unsqueeze(0).to(self.device)
        length = torch.tensor([max(1, min(len(clean_text(text).split()), MAX_LEN))])
        started = time.perf_counter()
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(encoded, length), dim=1)[0].cpu().tolist()
        latency = time.perf_counter() - started
        index = int(max(range(3), key=probabilities.__getitem__))
        return {"label": ID2LABEL[index], "probabilities": {ID2LABEL[i]: float(probabilities[i]) for i in range(3)}, "latency_seconds": latency}


class BertPredictor:
    """Load Colab exported Hugging Face sequence classifier artifacts."""

    def __init__(self, model_dir="models/bert", device=None):
        self.model_dir = Path(model_dir)
        if not (self.model_dir / "config.json").is_file():
            raise FileNotFoundError(f"BERT artifacts not found in {self.model_dir}. Download and extract the Colab ZIP there.")
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install transformers to use the BERT model.") from exc
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).to(self.device).eval()
        mapping = self.model.config.id2label
        self.id2label = {int(key): value for key, value in mapping.items()}
        labels_file = self.model_dir / "label_mapping.json"
        if labels_file.exists():
            self.id2label = {int(k): v for k, v in json.loads(labels_file.read_text(encoding="utf-8"))["id2label"].items()}

    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(**inputs).logits, dim=-1)[0].cpu().tolist()
        latency = time.perf_counter() - started
        names = [self.id2label.get(i, ID2LABEL[i]) for i in range(len(probabilities))]
        index = int(max(range(len(probabilities)), key=probabilities.__getitem__))
        return {"label": names[index], "probabilities": {names[i]: float(p) for i, p in enumerate(probabilities)}, "latency_seconds": latency}


def load_predictor(model="best", model_dir=None):
    """Construct a baseline or BERT predictor by model key."""
    if model.lower() in {"bert", "finbert"}:
        return BertPredictor(model_dir or "models/bert")
    return BaselinePredictor(model, model_dir or MODELS_DIR)
