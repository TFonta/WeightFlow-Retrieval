"""Compatibility shim: the implementation lives in ``weightflow.teachers.build``."""

import torch

from Dataset_Creation_v2.src.utils.io import OUT, config
from weightflow.teachers.build import build_semantic, semantic_shard


def shard(cfg, ctx, mined, f, gallery, local, start, stop, model, z):
    return semantic_shard(cfg, ctx, mined, f, gallery, start, stop, model, z)


def build(cfg):
    build_semantic(cfg, OUT)


def main():
    torch.set_num_threads(3)
    build_semantic(config(), OUT)
