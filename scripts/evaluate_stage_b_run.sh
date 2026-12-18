#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

if [[ $# == 0 || ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: evaluate_stage_b_run.sh RUN_DIR_OR_CHECKPOINT [--output DIR] [--device DEVICE]
Evaluate a specific Stage B training run. A run directory uses best.pt by default;
pass a .pt checkpoint path to select best.pt, latest.pt, or another checkpoint.
Reports default to <run directory>/evaluation.
Set WEIGHTFLOW_DRY_RUN=1 to print the command without evaluating.
HELP
    exit 0
fi

target="$1"
shift
output=
device=auto
while [[ $# -gt 0 ]]; do
    case "$1" in
        --output|--device)
            [[ $# -ge 2 && -n "$2" ]] || {
                printf 'Missing value for %s\n' "$1" >&2
                exit 2
            }
            if [[ $1 == --output ]]; then
                output="$2"
            else
                device="$2"
            fi
            shift 2
            ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done

if [[ -d "$target" || "$target" != *.pt ]]; then
    checkpoint="$target/best.pt"
    default_output="$target/evaluation"
else
    checkpoint="$target"
    default_output="$(dirname -- "$checkpoint")/evaluation"
fi
output="${output:-$default_output}"

if [[ ${WEIGHTFLOW_DRY_RUN:-0} != 1 && ! -f "$checkpoint" ]]; then
    printf 'Checkpoint does not exist: %s\n' "$checkpoint" >&2
    exit 1
fi

printf 'Evaluating checkpoint: %s\nEvaluation output: %s\n' "$checkpoint" "$output" >&2
wf_python Weights_Generation/evaluate.py \
    --checkpoint "$checkpoint" \
    --output "$output" \
    --device "$device"
