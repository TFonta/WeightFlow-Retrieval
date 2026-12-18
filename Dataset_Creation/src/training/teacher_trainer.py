"""Compatibility shim: the implementation lives in ``weightflow.teachers.trainer``."""

from weightflow.teachers.sampling import tensor_candidates  # noqa: F401
from weightflow.teachers.trainer import best_rank, teacher_rng, train_teachers


def train_batch(model, spec, reference, images, queries, pools, keys, probe_indices, config):
    """Old interface: return (weights [B, P], valid [B], diagnostics, resources)."""
    result = train_teachers(
        model, spec, reference, images, queries, pools, keys, config, probe_indices=probe_indices
    )
    return result.weights[0], result.valid[0], result.diagnostics, result.resources


__all__ = ["best_rank", "teacher_rng", "tensor_candidates", "train_batch"]
