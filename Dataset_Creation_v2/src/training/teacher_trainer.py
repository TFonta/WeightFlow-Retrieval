"""Compatibility shim: the implementation lives in ``weightflow.teachers.trainer``."""

import torch

from weightflow.teachers.trainer import train_teachers


def train_pair(model, spec, ref, z, queries, pools, confidence, keys, cfg, include_control=True):
    """Old interface: weights [arms, B, P] and losses [initial/final, arms, B]."""
    result = train_teachers(
        model, spec, ref, z, queries, pools, keys, cfg,
        confidence=confidence, control=include_control,
    )
    if not result.valid.all():
        raise FloatingPointError("Nonfinite teacher parameters or final loss")
    return result.weights, torch.stack((result.curves[..., 0], result.curves[..., -1]))
