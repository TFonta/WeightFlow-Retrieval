"""Compatibility shim: the implementation lives in ``weightflow.teachers.mining``."""

import torch

from Dataset_Creation_v2.src.utils.io import OUT, config, inputs
from weightflow.teachers import mining


def mine(cfg, f, h, signature):
    return mining.mine(cfg, f, h, signature, OUT)


def main():
    cfg = config()
    torch.set_num_threads(4)
    mine(cfg, *inputs(cfg))
