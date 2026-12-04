"""Train and evaluate bidirectional recurrent sentiment classifiers."""

import copy
import json
import shutil

import numpy as np
import torch
from sklearn.metrics import f1_score

from src.config import MAX_LEN, MODELS_DIR, REPORTS_DIR, set_seed
from src.data import load_data, make_dev_split
from src.evaluate import compute_metrics
from src.models import RNNClassifier
from src.preprocess import TweetDataset, Vocabulary, make_loader


def evaluate_model(model, loader, device):
    """Generate labels and predictions for a DataLoader."""
    model.eval()
    all_labels = []
    all_predictions = []
    with torch.no_grad():
        for input_ids, lengths, labels in loader:
            logits = model(input_ids.to(device), lengths.to(device))
            predictions = torch.argmax(logits, dim=1)
            all_labels.extend(labels.tolist())
            all_predictions.extend(predictions.cpu().tolist())
    return all_labels, all_predictions


def train_model(cell_type: str):
    """Train one recurrent variant with identical settings and early stopping."""
    set_seed()

    train_dataset = train_model.train_split
    dev_dataset = train_model.dev_split
    validation_dataset = train_model.validation_split
    vocabulary = train_model.vocabulary

    train_rows = TweetDataset(train_dataset, vocabulary, MAX_LEN)
    dev_rows = TweetDataset(dev_dataset, vocabulary, MAX_LEN)
    validation_rows = TweetDataset(validation_dataset, vocabulary, MAX_LEN)

    train_loader = make_loader(train_rows, shuffle=True)
    dev_loader = make_loader(dev_rows, shuffle=False)
    validation_loader = make_loader(validation_rows, shuffle=False)

    train_labels = np.asarray(train_dataset["label"], dtype=np.int64)
    counts = np.bincount(train_labels, minlength=3)
    weights = len(train_labels) / (3.0 * counts)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RNNClassifier(vocab_size=len(vocabulary), cell_type=cell_type)
    model = model.to(device)

    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_state = None
    best_dev_f1 = -1.0
    epochs_without_improvement = 0
    epochs_run = 0

    for epoch in range(1, 16):
        model.train()
        for input_ids, lengths, labels in train_loader:
            input_ids = input_ids.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        dev_labels, dev_predictions = evaluate_model(model, dev_loader, device)
        dev_macro_f1 = f1_score(
            dev_labels,
            dev_predictions,
            average="macro",
            zero_division=0,
        )
        epochs_run = epoch

        # Restore the model with the highest dev macro F1 after early stopping.
        if dev_macro_f1 > best_dev_f1:
            best_dev_f1 = dev_macro_f1
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= 3:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    best_path = MODELS_DIR / f"{cell_type}_best.pt"
    torch.save(best_state if best_state is not None else model.state_dict(), best_path)

    labels, predictions = evaluate_model(model, validation_loader, device)
    metrics = compute_metrics(labels, predictions)
    return metrics, epochs_run, best_dev_f1


def main() -> None:
    """Train recurrent variants and select the best one by dev macro F1."""
    set_seed()
    ds = load_data()
    train_split, dev_split = make_dev_split(ds["train"])

    vocabulary = Vocabulary(min_freq=2)
    vocabulary.build([row["text"] for row in train_split])
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    vocabulary.save(MODELS_DIR / "vocab.json")

    train_model.train_split = train_split
    train_model.dev_split = dev_split
    train_model.validation_split = ds["validation"]
    train_model.vocabulary = vocabulary

    all_metrics = {}
    all_dev_scores = {}
    summary = []
    for cell_type in ("lstm", "gru", "rnn"):
        set_seed()
        metrics, epochs_run, best_dev_f1 = train_model(cell_type)
        all_metrics[cell_type] = metrics
        all_dev_scores[cell_type] = best_dev_f1
        summary.append(
            (
                cell_type,
                metrics["accuracy"],
                metrics["macro_f1"],
                best_dev_f1,
                epochs_run,
            )
        )

    best_model_name = max(all_dev_scores, key=all_dev_scores.get)
    shutil.copyfile(
        MODELS_DIR / f"{best_model_name}_best.pt",
        MODELS_DIR / "best_model.pt",
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = REPORTS_DIR / "metrics.json"
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as file:
            existing = json.load(file)
    else:
        existing = {}
    existing.update(all_metrics)
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(existing, file, indent=2)

    print("model | accuracy | validation F1 | dev F1 | epochs run")
    print("------+----------+---------------+--------+-----------")
    for model_name, accuracy, macro_f1, dev_f1, epochs_run in summary:
        print(
            f"{model_name} | {accuracy:.4f} | {macro_f1:.4f} "
            f"| {dev_f1:.4f} | {epochs_run}"
        )


if __name__ == "__main__":
    main()
