"""Compatibility shim: the implementation lives in ``weightflow.teachers.analysis``."""

import torch

from Dataset_Creation_v2.src.utils.io import OUT, config
from weightflow.teachers.analysis import analyze_semantic


def analyze(cfg):
    analyze_semantic(cfg, OUT)


def main():
    torch.set_num_threads(4)
    analyze_semantic(config(), OUT)
