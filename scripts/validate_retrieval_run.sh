#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

if [[ $# == 0 || ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: validate_retrieval_run.sh STAGE_B_RUN_DIR_OR_CHECKPOINT
       [--run-name NAME] [--output DIR] [--device DEVICE]
Run the Stage A audit, validation-only retrieval tuning, and validation evaluation
for one Stage B run. A run directory uses best.pt; pass a .pt path to select a
specific checkpoint. Test metrics are not run by this validation launcher.
Results default to Retrieval/outputs/validation_<run-name>.
HELP
    exit 0
fi

target="$1"
shift
run_name=
output=
device=auto
while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-name|--output|--device)
            [[ $# -ge 2 && -n "$2" ]] || {
                printf 'Missing value for %s\n' "$1" >&2
                exit 2
            }
            case "$1" in
                --run-name) run_name="$2" ;;
                --output) output="$2" ;;
                --device) device="$2" ;;
            esac
            shift 2
            ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done

if [[ -d "$target" || "$target" != *.pt ]]; then
    checkpoint="$target/best.pt"
    default_run_name="$(basename -- "${target%/}")"
else
    checkpoint="$target"
    default_run_name="$(basename -- "$(dirname -- "$target")")"
fi
run_name="${run_name:-$default_run_name}"
[[ $run_name =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || {
    printf 'Run name must contain only letters, numbers, dots, underscores or hyphens\n' >&2
    exit 2
}
[[ -f "$checkpoint" ]] || {
    printf 'Stage B checkpoint does not exist: %s\n' "$checkpoint" >&2
    exit 1
}
output="${output:-$WF_ROOT/Retrieval/outputs/validation_${run_name}}"
tmp_config="$(mktemp "${TMPDIR:-/tmp}/weightflow-retrieval.XXXXXX")"
trap 'rm -f -- "$tmp_config"' EXIT

"$WF_CONDA" run --no-capture-output -n weightflow python -c '
from pathlib import Path
import sys
import yaml

from Weights_Generation.common import load_tensor, resolve

config_path, checkpoint_path, output_path, destination, device = sys.argv[1:]
checkpoint = Path(checkpoint_path).expanduser().resolve(strict=True)
state = load_tensor(checkpoint)
stage_a = resolve(state["config"]["data"]["weights_path"]).resolve(strict=True)
if not stage_a.is_file():
    raise FileNotFoundError(f"Stage A manifest does not exist: {stage_a}")

with Path(config_path).open() as stream:
    config = yaml.safe_load(stream)
config["data"]["stage_a"] = str(stage_a)
config["generator"]["checkpoint"] = str(checkpoint)
config["sweeps"]["checkpoints"] = [str(checkpoint)]
config["execution"]["device"] = device
config["output"] = str(Path(output_path).expanduser().resolve())
with Path(destination).open("w") as stream:
    yaml.safe_dump(config, stream, sort_keys=False)

retrieval_output = config["output"]
print(f"Generation checkpoint: {checkpoint}")
print(f"Compatible Stage A manifest: {stage_a}")
print(f"Validation output: {retrieval_output}")
print(f"Device: {device}")
' Retrieval/configs/retrieval.yaml "$checkpoint" "$output" "$tmp_config" "$device"

wf_python Retrieval/prepare.py --config "$tmp_config"
wf_python Retrieval/run_ablations.py --config "$tmp_config"
wf_python Retrieval/evaluate.py --config "$tmp_config" --split val
