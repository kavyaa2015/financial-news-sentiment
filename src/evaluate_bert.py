"""Evaluate downloaded BERT artifacts against the official validation split."""

import json
from pathlib import Path

from src.config import PROJECT_ROOT, REPORTS_DIR
from src.data import load_data
from src.evaluate import compute_metrics
from src.inference import BertPredictor


def evaluate_bert(model_dir="models/bert", output_dir=REPORTS_DIR):
    predictor = BertPredictor(model_dir)
    validation = load_data()["validation"]
    labels, predictions, rows = [], [], []
    total_latency = 0.0
    for row in validation:
        result = predictor.predict(row["text"])
        total_latency += result["latency_seconds"]
        predicted = next(key for key, value in predictor.id2label.items() if value == result["label"])
        labels.append(int(row["label"]))
        predictions.append(int(predicted))
        rows.append({"text": row["text"], "true_label": int(row["label"]), "predicted_label": int(predicted), "prediction": result["label"], "probabilities": result["probabilities"]})
    metrics = compute_metrics(labels, predictions)
    metrics["inference_seconds_total"] = total_latency
    metrics["inference_seconds_mean"] = total_latency / max(1, len(labels))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "bert_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "bert_predictions.jsonl").write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(evaluate_bert(), indent=2))
