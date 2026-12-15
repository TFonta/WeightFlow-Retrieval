"""Path resolution and Stage A interoperability shared by the entry points."""
# ruff: noqa: E402

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Dataset_Creation"))
from src.models.parameter_spec import batched_forward, flatten, unflatten
from src.models.retrieval_mlp import RetrievalMLP
from src.data.weights import normalization as stage_a_moments
from src.utils.io import device_for, digest, load_tensor, read_config, save_tensor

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


def retrieval_model(spec):
    matrices = [field["shape"] for field in spec if field["name"].endswith(".weight")]
    return RetrievalMLP(matrices[0][1], [shape[0] for shape in matrices[:-1]])
