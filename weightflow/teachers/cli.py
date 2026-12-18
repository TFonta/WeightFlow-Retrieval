"""Command-line entry points of the teacher stage (original and semantic Stage A)."""

import argparse
import os
from pathlib import Path

import torch

from weightflow.io import REPO_ROOT, add_config_args, config_from_args, locate

ORIGINAL_CONFIG = "configs/teachers/stage_a.yaml"
SEMANTIC_CONFIG = "configs/teachers/multi_positive.yaml"
# Where each shipped semantic config writes unless --output says otherwise.
SEMANTIC_OUTPUT = {
    "multi_positive": "Dataset_Creation_v2/outputs",
    "multi_positive_full": "Dataset_Creation_v2/outputs/stage_a_full",
    "multi_positive_train_only": "Dataset_Creation_v2/outputs/stage_a_train_only",
}

__all__ = [
    "extract",
    "build",
    "analyze",
    "build_semantic",
    "mine",
    "verify",
    "analyze_semantic",
    "semantic_output",
]


def _original(argv, description):
    p = argparse.ArgumentParser(description=description)
    add_config_args(p, ORIGINAL_CONFIG)
    p.add_argument(
        "--workdir",
        default="Dataset_Creation",
        help="Directory the config's relative storage paths refer to (default: Dataset_Creation)",
    )
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    os.chdir(REPO_ROOT / args.workdir)
    return cfg


def extract(argv=None):
    from weightflow.clip import extract_features

    extract_features(_original(argv, "Cache frozen CLIP features on Karpathy training data"))


def build(argv=None):
    from weightflow.teachers.build import build_single

    build_single(_original(argv, "Build or resume the original (single-positive) Stage A dataset"))


def analyze(argv=None):
    from weightflow.teachers.analysis import analyze_single

    p = argparse.ArgumentParser(
        description="Oracle diagnostics and within-query teacher diversity of an original dataset"
    )
    p.add_argument("--dataset", required=True, help="manifest.pt or the directory holding it")
    p.add_argument("--output")
    args = p.parse_args(argv)
    dataset = locate(args.dataset)
    analyze_single(dataset / "manifest.pt" if dataset.is_dir() else dataset, args.output)


def semantic_output(config, output=None):
    """Output directory of a semantic run: ``--output``, else the shipped default."""
    if output:
        return locate(output)
    stem = Path(config).stem
    if stem not in SEMANTIC_OUTPUT:
        raise SystemExit(f"--output is required for config {config}")
    return REPO_ROOT / SEMANTIC_OUTPUT[stem]


def _semantic(argv, description):
    p = argparse.ArgumentParser(description=description)
    add_config_args(p, SEMANTIC_CONFIG)
    p.add_argument("--output", help="Run directory (default depends on the config)")
    p.add_argument("--steps", type=int, help="Override optimizer updates per teacher")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    if args.steps is not None:
        if args.steps < 1:
            p.error("--steps must be positive")
        cfg["teacher"]["optimization_steps"] = args.steps
    if (
        cfg["dataset"]["split"] != "train"
        or not cfg["dataset"]["reuse_feature_cache"]
        or not cfg["teacher"]["reuse_original_configuration"]
    ):
        raise ValueError(
            "This experiment requires train captions, cached features and the original teacher settings"
        )
    return cfg, semantic_output(args.config, args.output)


def build_semantic(argv=None):
    from weightflow.teachers.build import build_semantic as run

    cfg, out = _semantic(argv, "Build or resume a semantic multi-positive Stage A dataset")
    torch.set_num_threads(3)
    run(cfg, out)


def mine(argv=None):
    from weightflow.teachers.build import semantic_inputs
    from weightflow.teachers.mining import mine as run

    cfg, out = _semantic(argv, "Mine semantic positives for a Stage A configuration")
    torch.set_num_threads(4)
    run(cfg, *semantic_inputs(cfg, out), out)


def verify(argv=None):
    from weightflow.teachers.verify import verify_semantic

    cfg, out = _semantic(argv, "Check every shard of a semantic dataset; write verification.json")
    torch.set_num_threads(3)
    verify_semantic(cfg, out)


def analyze_semantic(argv=None):
    from weightflow.teachers.analysis import analyze_semantic as run

    cfg, out = _semantic(argv, "Metrics and plots for a verified semantic dataset")
    torch.set_num_threads(4)
    run(cfg, out)
