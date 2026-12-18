"""Path resolution and Stage A interoperability shared by the entry points."""

from pathlib import Path

from weightflow.io import device_for, digest, load_tensor, read_config, save_tensor
from weightflow.mlp import RetrievalMLP, batched_forward, flatten, retrieval_model, unflatten
from weightflow.teachers.build import normalization as stage_a_moments

ROOT = Path(__file__).resolve().parents[1]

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
