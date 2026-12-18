#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

if [[ $# == 0 || ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: evaluate_stage_a_semantic.sh pilot|full|train-only --steps N --run NAME
Verify a custom semantic teacher run, then generate metrics and plots.
Use the same corpus, optimizer step count and run name as during training.
Reports are written to Dataset_Creation_v2/outputs/NAME/.
Set WEIGHTFLOW_DRY_RUN=1 to preview both commands without executing them.
HELP
    exit 0
fi

corpus="$1"
shift
steps=
run_name=
while [[ $# -gt 0 ]]; do
    case "$1" in
        --steps|--run)
            [[ $# -ge 2 ]] || { printf 'Missing value for %s\n' "$1" >&2; exit 2; }
            if [[ $1 == --steps ]]; then steps="$2"; else run_name="$2"; fi
            shift 2
            ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done
[[ $steps =~ ^[1-9][0-9]*$ && $run_name =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || {
    printf 'Provide --steps POSITIVE_INTEGER and --run NAME matching training\n' >&2
    exit 2
}
wf_semantic_paths "$corpus" "$run_name"
output="$WF_ROOT/Dataset_Creation_v2/outputs/$run_name"
if [[ ${WEIGHTFLOW_DRY_RUN:-0} != 1 && ! -f "$output/manifest.pt" ]]; then
    printf 'Missing %s/manifest.pt; finish the matching training run first.\n' "$output" >&2
    exit 1
fi

# Stop if verification fails; both commands receive identical provenance settings.
for command in verify analyze_weight_dataset; do
    wf_python "Dataset_Creation_v2/scripts/$command.py" --config "$WF_CONFIG" --steps "$steps"
done
if [[ ${WEIGHTFLOW_DRY_RUN:-0} != 1 ]]; then
    printf 'Evaluation complete. Reports and plots: %s\n' "$output"
fi
