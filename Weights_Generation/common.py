"""Compatibility shim: the shared helpers live in ``weightflow.io``/``weightflow.mlp``."""

from pathlib import Path

from weightflow.io import (  # noqa: F401
    REPO_ROOT as ROOT,
    device_for,
    digest,
    load_tensor,
    read_config,
    resolve,
    save_tensor,
)
from weightflow.mlp import batched_forward, flatten, retrieval_model, unflatten  # noqa: F401
from weightflow.teachers.build import normalization as stage_a_moments  # noqa: F401
