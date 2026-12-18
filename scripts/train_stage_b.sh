#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

if [[ $# == 0 || ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: train_stage_b.sh deepweightflow|residual_flow|pca_flow|semantic_full|all
Train the selected flow, automatically resuming its existing latest.pt.
Configuration and device settings come from the corresponding YAML file.
Set WEIGHTFLOW_DRY_RUN=1 to inspect commands (YAML is still read).
HELP
    exit 0
fi
[[ $# == 1 ]] || { printf 'Expected one flow name\n' >&2; exit 2; }
if [[ $1 == all ]]; then
    for model in deepweightflow residual_flow pca_flow semantic_full; do
        bash "$WF_ROOT/scripts/train_stage_b.sh" "$model"
    done
    exit 0
fi
wf_flow_paths "$1"
args=(Weights_Generation/train.py --config "$WF_CONFIG")
if [[ -f "$WF_OUTPUT/latest.pt" ]]; then
    args+=(--resume "$WF_OUTPUT/latest.pt")
fi
wf_python "${args[@]}"
