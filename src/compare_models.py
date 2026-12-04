"""Build a model comparison report from actual validation artifacts."""

import json
from pathlib import Path

from src.config import PROJECT_ROOT, REPORTS_DIR


def build_comparison(reports_dir=REPORTS_DIR):
    reports_dir = Path(reports_dir)
    metrics_path = reports_dir / "metrics.json"
    baseline = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    bert_path = reports_dir / "bert_metrics.json"
    if bert_path.exists():
        baseline["bert"] = json.loads(bert_path.read_text(encoding="utf-8"))
    baseline = {key: val for key, val in baseline.items() if key in {"rnn", "lstm", "gru", "bert"}}
    out = {"status": "complete" if "bert" in baseline else "pending_bert_colab_execution", "models": baseline}
    if "bert" in baseline:
        strongest = max((baseline[m]["macro_f1"] for m in ("rnn", "lstm", "gru") if m in baseline), default=None)
        out["bert_macro_f1_improvement_percentage_points"] = (baseline["bert"]["macro_f1"] - strongest) * 100 if strongest is not None else None
        predictions_path = reports_dir / "bert_predictions.jsonl"
        if predictions_path.exists():
            errors = []
            for line in predictions_path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row.get("true_label") != row.get("predicted_label"):
                    errors.append({key: row[key] for key in ("text", "true_label", "predicted_label", "prediction")})
                    if len(errors) == 5:
                        break
            out["bert_representative_misclassifications"] = errors
    (reports_dir / "model_comparison.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    reports_dir.mkdir(parents=True, exist_ok=True)
    available = [(name.upper(), val) for name, val in baseline.items()]
    if available:
        import os
        os.environ["MPLCONFIGDIR"] = str(reports_dir / ".mplconfig")
        os.environ["MPLBACKEND"] = "Agg"
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar([x[0] for x in available], [x[1]["macro_f1"] for x in available], color="#2563eb")
        ax.set_ylabel("Validation macro F1")
        ax.set_ylim(0, 1)
        ax.set_title("Official validation model comparison")
        fig.tight_layout()
        (reports_dir / "figures").mkdir(exist_ok=True)
        fig.savefig(reports_dir / "figures" / "macro_f1_comparison.png", dpi=160)
        plt.close(fig)
        for name, result in baseline.items():
            fig, ax = plt.subplots(figsize=(4.5, 4))
            ax.imshow(result["confusion_matrix"], cmap="Blues")
            ax.set_xticks(range(3), ["Bearish", "Bullish", "Neutral"], rotation=30, ha="right")
            ax.set_yticks(range(3), ["Bearish", "Bullish", "Neutral"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(f"{name.upper()} confusion matrix")
            for i, row in enumerate(result["confusion_matrix"]):
                for j, value in enumerate(row):
                    ax.text(j, i, str(value), ha="center", va="center")
            fig.tight_layout()
            fig.savefig(reports_dir / "figures" / f"{name}_confusion_matrix.png", dpi=160)
            plt.close(fig)
    return out


if __name__ == "__main__":
    print(json.dumps(build_comparison(), indent=2))
