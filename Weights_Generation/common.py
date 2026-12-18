"""Path resolution and Stage A interoperability shared by the entry points."""
# ruff: noqa: E402

import sys
from pathlib import Path

from weightflow.io import device_for, digest, load_tensor, read_config, save_tensor
from weightflow.mlp import RetrievalMLP, batched_forward, flatten, retrieval_model, unflatten

ROOT = Path(__file__).resolve().parents[1]
# TODO phase 2: still needed for the old `src.data.weights` import below.
sys.path.insert(0, str(ROOT / "Dataset_Creation"))
from src.data.weights import normalization as stage_a_moments

__all__ = [
    "batched_forward",
    "flatten",
    "unflatten",
    "stage_a_moments",
    "device_for",
    "digest",
    "load_tensor",
    "read_config",
    "save_tensor",
    "resolve",
    "retrieval_model",
]


def resolve(path):
    return ROOT / Path(path).expanduser()
