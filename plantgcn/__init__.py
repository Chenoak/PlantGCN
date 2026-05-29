"""Core training API for PlantGCN."""

from .main_2 import run_scNET
from .MultyGraphModel_2 import scNET
from .Utils import load_embeddings, propagation, run_signature

__all__ = [
    "run_scNET",
    "load_embeddings",
    "scNET",
    "propagation",
    "run_signature",
]
