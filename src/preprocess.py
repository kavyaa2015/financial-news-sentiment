"""Text cleaning, vocabulary, and PyTorch data helpers."""

import json
import re
from collections import Counter
from typing import Dict, Tuple

import torch
from torch.utils.data import Dataset, DataLoader

from src.config import MAX_LEN, MODELS_DIR

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"(?:^|(?<=\s))@[\w]+")


def clean_text(text: str) -> str:
    """Clean a tweet while preserving sentiment-bearing terms and tickers."""
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = text.replace("#", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


class Vocabulary:
    """Token vocabulary with padding and unknown special tokens."""

    def __init__(self, min_freq: int = 2) -> None:
        """Initialize an empty vocabulary."""
        self.min_freq = min_freq
        self.token2idx: Dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
        self.idx2token: Dict[int, str] = {0: "<PAD>", 1: "<UNK>"}

    def build(self, texts) -> None:
        """Build the vocabulary from a collection of texts only."""
        counts = Counter()
        for text in texts:
            counts.update(clean_text(text).split())
        for token, count in counts.most_common():
            if count >= self.min_freq:
                if token not in self.token2idx:
                    index = len(self.token2idx)
                    self.token2idx[token] = index
                    self.idx2token[index] = token

    def encode(self, text: str, max_len: int) -> torch.Tensor:
        """Encode, truncate, and pad a text to a fixed length."""
        if not text or not text.strip():
            raise ValueError("Input text must not be empty.")
        tokens = clean_text(text).split()[:max_len]
        ids = [self.token2idx.get(token, 1) for token in tokens]
        ids = ids + [0] * (max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def save(self, path) -> None:
        """Save vocabulary mappings and minimum frequency as JSON."""
        path = str(path)
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {
            "token2idx": self.token2idx,
            "idx2token": {str(index): token for index, token in self.idx2token.items()},
            "min_freq": self.min_freq,
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path) -> "Vocabulary":
        """Load a vocabulary from a JSON file."""
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
        vocabulary = cls(min_freq=data["min_freq"])
        vocabulary.token2idx = data["token2idx"]
        vocabulary.idx2token = {int(index): token for index, token in data["idx2token"].items()}
        return vocabulary

    def __len__(self) -> int:
        """Return the vocabulary size."""
        return len(self.token2idx)


class TweetDataset(Dataset):
    """Dataset returning encoded IDs, sequence length, and label."""

    def __init__(self, split, vocabulary: Vocabulary, max_len: int = MAX_LEN) -> None:
        """Initialize the dataset from a Hugging Face split."""
        self.split = split
        self.vocabulary = vocabulary
        self.max_len = max_len

    def __len__(self) -> int:
        """Return the number of tweets."""
        return len(self.split)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, int]:
        """Return encoded IDs, effective length, and sentiment label."""
        row = self.split[index]
        cleaned = clean_text(row["text"])
        length = max(1, min(len(cleaned.split()), self.max_len))
        input_ids = self.vocabulary.encode(row["text"], self.max_len)
        return input_ids, length, int(row["label"])


def make_loader(dataset: Dataset, shuffle: bool = False) -> DataLoader:
    """Create a 64-sample DataLoader for a tweet dataset."""
    return DataLoader(dataset, batch_size=64, shuffle=shuffle)
