"""Shared utilities for the audio-EPIC project."""

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducible experiments.

    Fixes Python, NumPy, and PyTorch (CPU and CUDA) RNG seeds, and when CUDA
    is available also sets cuDNN to deterministic mode and disables benchmark.
    Sets PYTHONHASHSEED for hash-based operations.

    Args:
        seed: Random seed value. Defaults to 42.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
