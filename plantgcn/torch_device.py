"""Central torch device selection for training / utilities (CUDA > MPS > CPU)."""
from __future__ import annotations

import torch


def select_training_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
