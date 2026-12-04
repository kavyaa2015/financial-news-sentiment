"""CLI and Python entry point for financial sentiment prediction."""

import argparse
import json

from src.inference import load_predictor


def predict(text, model="best", model_dir=None):
    """Predict sentiment for a raw financial text paragraph."""
    return load_predictor(model, model_dir).predict(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="Financial headline, tweet, or paragraph")
    parser.add_argument("--model", choices=["best", "rnn", "lstm", "gru", "bert"], default="best")
    parser.add_argument("--model-dir", help="Optional model artifact directory")
    args = parser.parse_args()
    print(json.dumps(predict(args.text, args.model, args.model_dir), indent=2))


if __name__ == "__main__":
    main()
