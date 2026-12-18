"""Resume and orchestrate the full semantic Stage A/B/C experiment."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from Weights_Generation.common import read_config
from weightflow.retrieval.experiment import signature_ok


ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "Dataset_Creation_v2"
STAGE_A_CONFIG = V2 / "configs/multi_positive_full.yaml"
STAGE_A_OUT = V2 / "outputs/stage_a_full"
STAGE_B_DATA_CONFIG = V2 / "configs/multi_positive_train_only.yaml"
STAGE_B_DATA_OUT = V2 / "outputs/stage_a_train_only"
STAGE_B_CONFIG = ROOT / "Weights_Generation/configs/residual_flow_semantic_full.yaml"
STAGE_B_OUT = ROOT / "Weights_Generation/outputs/semantic_full"
STAGE_C_CONFIG = ROOT / "Retrieval/configs/semantic_full.yaml"
STAGE_C_OUT = ROOT / "Retrieval/outputs/semantic_full"


def command(label, args, *, stage_a_run=None):
    log_dir = STAGE_A_OUT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{label}.log"
    env = os.environ.copy()
    if stage_a_run:
        env["WEIGHTFLOW_V2_RUN"] = stage_a_run
    cmd = [sys.executable, *map(str, args)]
    progress = V2 / "PROGRESS.md"
    with progress.open("a") as notes:
        notes.write(
            f"\n- {datetime.now(timezone.utc).isoformat()} — Started {label}. Command: "
            f"`{('WEIGHTFLOW_V2_RUN=' + stage_a_run + ' ') if stage_a_run else ''}conda run -n weightflow python {' '.join(map(str, args))}`. Log: `{log_path.relative_to(ROOT)}`.\n"
        )
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{datetime.now(timezone.utc).isoformat()}] {' '.join(cmd)}\n")
        log.flush()
        with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT) as proc:
            while True:
                try:
                    status = proc.wait(timeout=300)
                    if status:
                        raise subprocess.CalledProcessError(status, cmd)
                    break
                except subprocess.TimeoutExpired:
                    if label == "stage_a_train_only_build":
                        shards = sum(1 for _ in (STAGE_B_DATA_OUT / "shards").glob("*.pt"))
                        detail = f"{shards} train-only shards saved"
                    elif label == "stage_b_train" and (STAGE_B_OUT / "history.json").exists():
                        detail = f"{len(json.loads((STAGE_B_OUT / 'history.json').read_text()))} completed epochs"
                    else:
                        continue
                    with progress.open("a") as notes:
                        notes.write(f"- {datetime.now(timezone.utc).isoformat()} — {detail}.\n")
    with progress.open("a") as notes:
        notes.write(f"- {datetime.now(timezone.utc).isoformat()} — Completed {label}.\n")
    print(f"{label}: completed (log: {log_path.relative_to(ROOT)})", flush=True)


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


def run_stage_a_dataset(label, config_path, output, run_name, expected_eligible=None, analyze=True):
    if not verified_dataset(config_path, output, expected_eligible):
        wait_for_build_lock(output)
        command(
            f"{label}_build",
            [
                V2 / "scripts/build_weight_dataset.py",
                "--config",
                config_path,
            ],
            stage_a_run=run_name,
        )
        command(
            f"{label}_verify",
            [V2 / "scripts/verify.py", "--config", config_path],
            stage_a_run=run_name,
        )
        if not verified_dataset(config_path, output, expected_eligible):
            raise RuntimeError(f"{label} manifest did not pass the required integrity checks")
    else:
        print(
            f"{label}: verified teacher dataset exists; skipping build and verification.",
            flush=True,
        )
    if analyze:
        if not analyzed_dataset(config_path, output):
            command(
                f"{label}_analysis",
                [V2 / "scripts/analyze_weight_dataset.py", "--config", config_path],
                stage_a_run=run_name,
            )
        if not analyzed_dataset(config_path, output):
            raise RuntimeError(f"{label} diagnostics are incomplete or stale")


def run_stage_a():
    run_stage_a_dataset("stage_a_full", STAGE_A_CONFIG, STAGE_A_OUT, "stage_a_full")


def run_stage_a_train_only():
    cfg = read_config(STAGE_B_DATA_CONFIG)
    run_stage_a_dataset(
        "stage_a_train_only",
        STAGE_B_DATA_CONFIG,
        STAGE_B_DATA_OUT,
        "stage_a_train_only",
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
    args = [ROOT / "Weights_Generation/train.py", "--config", STAGE_B_CONFIG]
    latest = STAGE_B_OUT / "latest.pt"
    if latest.exists():
        args.extend(["--resume", latest])
    command("stage_b_train", args)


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
    command(
        "stage_b_evaluate",
        [
            ROOT / "Weights_Generation/evaluate.py",
            "--checkpoint",
            STAGE_B_OUT / "best.pt",
            "--output",
            STAGE_B_OUT / "evaluation",
        ],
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
        command("stage_c_fixed_protocol", [ROOT / "Retrieval/evaluate_semantic_locked.py"])
    with (V2 / "PROGRESS.md").open("a") as notes:
        notes.write("\n## Completed full comparison\n\n")
        notes.write((result / "REPORT.md").read_text())
        notes.write(
            f"\nVerified train-only corpus: {STAGE_B_DATA_OUT.relative_to(ROOT)}/verification.json. "
            f"Flow checkpoint: {STAGE_B_OUT.relative_to(ROOT)}/best.pt. "
            f"Per-seed results and paired intervals: {result.relative_to(ROOT)}.\n"
        )


def main():
    actions = {
        "stage-a": run_stage_a,
        "stage-a-train-only": run_stage_a_train_only,
        "stage-b": run_stage_b,
        "stage-b-eval": run_stage_b_evaluation,
        "stage-c": run_stage_c,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", *actions), default="all")
    stage = parser.parse_args().stage
    if stage == "all":
        for action in actions.values():
            action()
    else:
        actions[stage]()
