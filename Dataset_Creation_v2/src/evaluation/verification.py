"""Compatibility shim: the implementation lives in ``weightflow.teachers.verify``."""

import torch

from Dataset_Creation_v2.src.utils.io import OUT, config
from weightflow.teachers.verify import verify_semantic


def verify(cfg):
    verify_semantic(cfg, OUT)


def main():
    torch.set_num_threads(3)
    verify_semantic(config(), OUT)
