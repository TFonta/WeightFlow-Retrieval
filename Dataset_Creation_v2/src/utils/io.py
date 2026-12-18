"""Command-line settings of the semantic Stage A scripts (output directory, config).

The implementation lives in ``weightflow.teachers``.
"""

import argparse
import os
from pathlib import Path

from weightflow.io import digest, file_digest, load_tensor, read_config, save_tensor  # noqa: F401
from weightflow.teachers.build import semantic_inputs

HERE = Path(__file__).resolve().parents[2]
ROOT = HERE.parent
OUT = HERE / "outputs"
run = os.environ.get("WEIGHTFLOW_V2_RUN")
if run:
    if not run.isidentifier():
        raise ValueError("WEIGHTFLOW_V2_RUN must be a simple run name")
    OUT = OUT / run


def config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/teachers/multi_positive.yaml")
    parser.add_argument("--steps", type=int, help="Override optimizer updates per teacher")
    args = parser.parse_args()
    cfg = read_config(args.config)
    if args.steps is not None:
        if args.steps < 1:
            parser.error("--steps must be positive")
        cfg["teacher"]["optimization_steps"] = args.steps
    if (
        cfg["dataset"]["split"] != "train"
        or not cfg["dataset"]["reuse_feature_cache"]
        or not cfg["teacher"]["reuse_original_configuration"]
    ):
        raise ValueError(
            "This experiment requires train captions, cached features and the original teacher settings"
        )
    return cfg


def inputs(cfg):
    return semantic_inputs(cfg, OUT)
