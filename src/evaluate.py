"""Evaluation metrics for the three-class sentiment classifier."""

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.config import ID2LABEL


def compute_metrics(y_true, y_pred):
    """Compute accuracy, macro F1, per-class metrics, and confusion matrix."""
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    precision, recall, class_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        zero_division=0,
    )

    per_class = {}
    for label_id in (0, 1, 2):
        per_class[ID2LABEL[label_id]] = {
            "precision": float(precision[label_id]),
            "recall": float(recall[label_id]),
            "f1": float(class_f1[label_id]),
        }

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }
