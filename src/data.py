"""Dataset loading and stratified development-split helpers."""

import numpy as np
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from src.config import SEED


def load_data():
    """Load the official financial tweet sentiment dataset."""
    return load_dataset("zeroshot/twitter-financial-news-sentiment")


def split_sizes(ds):
    """Return the real size of every dataset split."""
    return {split_name: len(split) for split_name, split in ds.items()}


def make_dev_split(train_ds):
    """Create a stratified 90/10 train/development split of the official train set."""
    indices = np.arange(len(train_ds))
    labels = np.asarray(train_ds["label"])
    train_indices, dev_indices = train_test_split(
        indices,
        test_size=0.10,
        random_state=SEED,
        stratify=labels,
    )
    return train_ds.select(train_indices), train_ds.select(dev_indices)
