"""Project configuration and reproducibility settings."""

import random
from pathlib import Path

import numpy as np
import torch

SEED = 42
ID2LABEL = {0: "Bearish", 1: "Bullish", 2: "Neutral"}
LABEL2ID = {"Bearish": 0, "Bullish": 1, "Neutral": 2}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models" / "rnn"
REPORTS_DIR = PROJECT_ROOT / "reports"
MAX_LEN = 50


def set_seed() -> None:
    """Seed Python, NumPy, and PyTorch for reproducible experiments."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
