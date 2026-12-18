import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
ROOT = HERE.parent
# TODO phase 2: build.py/verification.py/analysis.py still import the old `src.*` modules.
sys.path.insert(0, str(ROOT / "Dataset_Creation"))
from weightflow.io import digest, file_digest, load_tensor, read_config, save_tensor as save_tensor  # noqa: E402

OUT = HERE / "outputs"
run = os.environ.get("WEIGHTFLOW_V2_RUN")
if run:
    if not run.isidentifier():
        raise ValueError("WEIGHTFLOW_V2_RUN must be a simple run name")
    OUT = OUT / run


def config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=HERE / "configs/multi_positive.yaml")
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
    ds = cfg["dataset"]
    f = load_tensor(ROOT / ds["features"])
    h = load_tensor(ROOT / ds["original_manifest"])
    if (
        f["metadata"] != h["metadata"]["encoder"]
        or file_digest(ROOT / ds["features"]) != h["metadata"]["features_sha256"]
    ):
        raise ValueError("Source features differ from the original teacher cache")
    signature = digest([cfg, h["metadata"]["run_id"], "semantic-v2.1"])
    return f, h, signature
