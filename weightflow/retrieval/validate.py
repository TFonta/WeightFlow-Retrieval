"""Validation-only retrieval for one Stage B run: audit, selection and validation metrics."""

import argparse
from pathlib import Path

from weightflow.flow.models import checkpoint_path
from weightflow.io import load_tensor, read_config, resolve
from weightflow.retrieval.evaluate import evaluate
from weightflow.retrieval.features import prepare
from weightflow.retrieval.select import select

__all__ = ["validate", "main"]


def validate(checkpoint, output=None, device="auto", config="configs/retrieval/retrieval.yaml"):
    """Run prepare, select and the validation evaluation for one generator checkpoint.

    Test metrics are not computed here. The Stage A manifest is the one the checkpoint was
    trained on, and the results default to ``Retrieval/outputs/validation_<run name>``.
    """
    checkpoint = checkpoint_path(checkpoint).expanduser().resolve(strict=True)
    stage_a = resolve(load_tensor(checkpoint)["config"]["data"]["weights_path"]).resolve(strict=True)
    output = Path(output) if output else resolve(f"Retrieval/outputs/validation_{checkpoint.parent.name}")
    cfg = read_config(config)
    cfg["data"]["stage_a"] = str(stage_a)
    cfg["generator"]["checkpoint"] = str(checkpoint)
    cfg["sweeps"]["checkpoints"] = [str(checkpoint)]
    cfg["execution"]["device"] = device
    cfg["output"] = str(output.expanduser().resolve())
    print(f"Generation checkpoint: {checkpoint}\nCompatible Stage A manifest: {stage_a}")
    print(f"Validation output: {cfg['output']}\nDevice: {device}", flush=True)
    print(prepare(cfg))
    select(cfg)
    evaluate(cfg, "val")


def main(argv=None):
    p = argparse.ArgumentParser(description=validate.__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", required=True, help="Checkpoint file or Stage B run directory")
    p.add_argument("--output")
    p.add_argument("--device", default="auto")
    p.add_argument("--config", default="configs/retrieval/retrieval.yaml")
    a = p.parse_args(argv)
    validate(a.checkpoint, a.output, a.device, a.config)
