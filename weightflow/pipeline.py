"""Resumable end-to-end runs: the original experiment and the full semantic Stage A/B/C run.

Every step is a ``python -m weightflow ...`` subprocess, so a step runs exactly as it does
by hand. The semantic run checks what is already on disk (verified teachers, a finished
flow, an accepted comparison) and skips completed stages.
"""

import argparse
import fcntl
import json
import subprocess
import sys
import time
from datetime import datetime, timezone

import torch

from weightflow.io import REPO_ROOT as ROOT
from weightflow.io import read_config
from weightflow.retrieval.experiment import signature_ok

__all__ = ["main", "run_original", "run_semantic"]

STAGE_A_CONFIG = ROOT / "configs/teachers/multi_positive_full.yaml"
STAGE_A_OUT = ROOT / "Dataset_Creation_v2/outputs/stage_a_full"
STAGE_B_DATA_CONFIG = ROOT / "configs/teachers/multi_positive_train_only.yaml"
STAGE_B_DATA_OUT = ROOT / "Dataset_Creation_v2/outputs/stage_a_train_only"
STAGE_B_CONFIG = ROOT / "configs/flow/residual_flow_semantic_full.yaml"
STAGE_B_OUT = ROOT / "Weights_Generation/outputs/semantic_full"
STAGE_C_CONFIG = ROOT / "configs/retrieval/semantic_full.yaml"
STAGE_C_BASELINE = ROOT / "configs/retrieval/retrieval.yaml"
STAGE_C_OUT = ROOT / "Retrieval/outputs/semantic_full"

ORIGINAL_FLOWS = ("deepweightflow", "residual_flow", "pca_flow")
ORIGINAL_CORPORA = {"pilot": "stage_a", "full": "stage_a_full"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def command(label, *args, log_dir=None):
    """Run ``weightflow ARGS``; with ``log_dir`` the output goes to ``log_dir/label.log``."""
    cmd = [sys.executable, "-u", "-m", "weightflow", *map(str, args)]
    if log_dir is None:
        print(f"[{label}] {' '.join(cmd[3:])}", flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
        return
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{label}.log"
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{_now()}] {' '.join(cmd)}\n")
        log.flush()
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f"{label}: completed (log: {log_path.relative_to(ROOT)})", flush=True)


def semantic_command(label, *args):
    command(label, *args, log_dir=STAGE_A_OUT / "logs")


def wait_for_build_lock(output):
    lock_path = output / ".build.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        with lock_path.open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(stream, fcntl.LOCK_UN)
                return
            except BlockingIOError:
                print("Waiting for another Stage A builder to release its lock.", flush=True)
        time.sleep(30)


def verified_dataset(config_path, output, expected_eligible=None):
    manifest_path = output / "manifest.pt"
    report_path = output / "verification.json"
    if not manifest_path.exists() or not report_path.exists():
        return False
    header = torch.load(manifest_path, map_location="cpu", weights_only=False)
    report = json.loads(report_path.read_text())
    cfg = read_config(config_path)
    expected = cfg["dataset"]["max_queries"]
    checks = report.get("checks", {})
    valid = (
        report.get("status") == "passed"
        and report.get("queries") == expected
        and report.get("semantic_teachers") == expected * cfg["teacher"]["num_models_per_query"]
        and report.get("matched_controls") == 0
        and report.get("run_id") == header["metadata"]["run_id"]
        and header["metadata"]["semantic_configuration"] == cfg
        and bool(checks)
        and all(value is True for value in checks.values())
    )
    if expected_eligible is not None:
        loader = report.get("stage_b_loader", {})
        valid = (
            valid
            and loader.get("eligible_queries") == expected_eligible
            and loader.get("excluded_official_split_queries") == 0
        )
    return valid


def analyzed_dataset(config_path, output):
    report_path = output / "analysis.json"
    outputs = (
        report_path,
        output / "per_query.csv",
        output / "comparison.csv",
        output / "final_metrics.csv",
        output / "retrieval_comparison.png",
        output / "teacher_diversity.png",
    )
    if not all(path.exists() for path in outputs):
        return False
    header = torch.load(output / "manifest.pt", map_location="cpu", weights_only=False)
    report = json.loads(report_path.read_text())
    cfg = read_config(config_path)
    return (
        report.get("run_id") == header["metadata"]["run_id"]
        and report.get("configuration") == cfg
        and report.get("queries") == cfg["dataset"]["max_queries"]
        and report.get("valid_teachers")
        == cfg["dataset"]["max_queries"] * cfg["teacher"]["num_models_per_query"]
    )


def run_stage_a_dataset(label, config_path, output, expected_eligible=None, analyze=True):
    options = ("--config", config_path, "--output", output)
    if not verified_dataset(config_path, output, expected_eligible):
        wait_for_build_lock(output)
        semantic_command(f"{label}_build", "teachers", "build-semantic", *options)
        semantic_command(f"{label}_verify", "teachers", "verify", *options)
        if not verified_dataset(config_path, output, expected_eligible):
            raise RuntimeError(f"{label} manifest did not pass the required integrity checks")
    else:
        print(f"{label}: verified teacher dataset exists; skipping build and verification.")
    if analyze:
        if not analyzed_dataset(config_path, output):
            semantic_command(f"{label}_analysis", "teachers", "analyze-semantic", *options)
        if not analyzed_dataset(config_path, output):
            raise RuntimeError(f"{label} diagnostics are incomplete or stale")


def run_stage_a():
    run_stage_a_dataset("stage_a_full", STAGE_A_CONFIG, STAGE_A_OUT)


def run_stage_a_train_only():
    cfg = read_config(STAGE_B_DATA_CONFIG)
    run_stage_a_dataset(
        "stage_a_train_only",
        STAGE_B_DATA_CONFIG,
        STAGE_B_DATA_OUT,
        expected_eligible=cfg["dataset"]["max_queries"],
        analyze=False,
    )


def stage_b_complete():
    history_path = STAGE_B_OUT / "history.json"
    latest_path = STAGE_B_OUT / "latest.pt"
    if (
        not (STAGE_B_OUT / "best.pt").exists()
        or not history_path.exists()
        or not latest_path.exists()
    ):
        return False
    cfg = read_config(STAGE_B_CONFIG)
    history = json.loads(history_path.read_text())
    checkpoint = torch.load(latest_path, map_location="cpu", weights_only=False)
    if (
        checkpoint.get("config") != cfg
        or checkpoint.get("run_id")
        != json.loads((STAGE_B_DATA_OUT / "verification.json").read_text())["run_id"]
    ):
        raise ValueError("Semantic checkpoint provenance differs from the verified teacher run")
    return bool(history) and (
        history[-1]["epoch"] >= cfg["training"]["epochs"]
        or checkpoint["stale"] >= cfg["training"]["patience"]
    )


def run_stage_b():
    if not verified_dataset(STAGE_A_CONFIG, STAGE_A_OUT) or not verified_dataset(
        STAGE_B_DATA_CONFIG,
        STAGE_B_DATA_OUT,
        expected_eligible=read_config(STAGE_B_DATA_CONFIG)["dataset"]["max_queries"],
    ):
        raise RuntimeError("Both full and train-only Stage A datasets must pass validation")
    if stage_b_complete():
        print("Stage B: complete checkpoint exists; skipping training.", flush=True)
        return
    semantic_command("stage_b_train", "flow", "train", "--config", STAGE_B_CONFIG, "--resume", "auto")


def stage_b_evaluation_complete():
    report = STAGE_B_OUT / "evaluation/summary.json"
    best = STAGE_B_OUT / "best.pt"
    return (
        report.exists() and best.exists() and report.stat().st_mtime_ns >= best.stat().st_mtime_ns
    )


def run_stage_b_evaluation():
    if not stage_b_complete():
        raise RuntimeError("A completed Stage B checkpoint is required")
    if stage_b_evaluation_complete():
        print("Stage B evaluation: validated report exists; skipping.", flush=True)
        return
    semantic_command(
        "stage_b_evaluate",
        "flow",
        "evaluate",
        "--checkpoint",
        STAGE_B_OUT,
        "--output",
        STAGE_B_OUT / "evaluation",
    )


def run_stage_c():
    """Resume the completed semantic comparison using its fixed protocol."""
    result = STAGE_C_OUT / "comparison"
    report = result / "comparison.json"
    if not (
        report.exists()
        and (result / "REPORT.md").exists()
        and signature_ok(
            json.loads(report.read_text()).get("semantic_signature"),
            read_config(STAGE_C_CONFIG),
        )
    ):
        semantic_command(
            "stage_c_fixed_protocol",
            "retrieval",
            "evaluate",
            "--config",
            STAGE_C_CONFIG,
            "--compare-with",
            STAGE_C_BASELINE,
        )
    print(f"Comparison report: {(result / 'REPORT.md').relative_to(ROOT)}", flush=True)


SEMANTIC_STAGES = {
    "stage-a": run_stage_a,
    "stage-a-train-only": run_stage_a_train_only,
    "stage-b": run_stage_b,
    "stage-b-eval": run_stage_b_evaluation,
    "stage-c": run_stage_c,
}


def run_semantic(stage="all"):
    if stage == "all":
        for action in SEMANTIC_STAGES.values():
            action()
    else:
        SEMANTIC_STAGES[stage]()


def run_original():
    """Original pilot and full teachers, the three flows, diagnostics and retrieval."""
    for corpus, name in ORIGINAL_CORPORA.items():
        config = f"configs/teachers/{name}.yaml"
        command(f"extract_{corpus}", "teachers", "extract", "--config", config)
        command(f"build_{corpus}", "teachers", "build", "--config", config)
        command(f"analyze_{corpus}", "teachers", "analyze", "--dataset", f"Dataset_Creation/outputs/{name}")
    for flow in ORIGINAL_FLOWS:
        config = f"configs/flow/{flow}.yaml"
        out = read_config(ROOT / config)["training"]["output"]
        command(f"train_{flow}", "flow", "train", "--config", config, "--resume", "auto")
        command(f"evaluate_{flow}", "flow", "evaluate", "--checkpoint", out, "--output", f"{out}/evaluation")
    retrieval = ("--config", "configs/retrieval/retrieval.yaml")
    command("prepare", "retrieval", "prepare", *retrieval)
    command("select", "retrieval", "select", *retrieval)
    for split in ("val", "test"):
        command(f"evaluate_{split}", "retrieval", "evaluate", *retrieval, "--split", split)
    # The controls compare against the ranks saved by the test evaluation.
    command("controls", "retrieval", "controls", *retrieval)
    for split in ("val", "test"):
        command(f"plots_{split}", "retrieval", "plots", *retrieval, "--split", split)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="run", required=True)
    sub.add_parser("original", help="Original experiment: teachers, three flows, retrieval")
    semantic = sub.add_parser("semantic", help="Resumable semantic Stage A/B/C run")
    semantic.add_argument("--stage", choices=("all", *SEMANTIC_STAGES), default="all")
    args = p.parse_args(argv)
    if args.run == "original":
        run_original()
    else:
        run_semantic(args.stage)
