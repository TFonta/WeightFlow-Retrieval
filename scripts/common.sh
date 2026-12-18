#!/usr/bin/env bash
# Shared launcher setup. Source this file; invoke the other scripts directly.
set -euo pipefail

WF_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WF_CONDA="${CONDA_EXE:-conda}"
cd -- "$WF_ROOT"

wf_run() {
    printf '+ ' >&2
    printf '%q ' "$@" >&2
    printf '\n' >&2
    if [[ "${WEIGHTFLOW_DRY_RUN:-0}" != 1 ]]; then
        "$@"
    fi
}

wf_python() {
    wf_run "$WF_CONDA" run --no-capture-output -n weightflow python -u "$@"
}

# Resolve the four existing flow experiments from their YAML files.
wf_flow_paths() {
    case "$1" in
        deepweightflow|residual_flow|pca_flow) WF_CONFIG="Weights_Generation/configs/$1.yaml" ;;
        semantic_full) WF_CONFIG="Weights_Generation/configs/residual_flow_semantic_full.yaml" ;;
        *) printf 'Unknown flow: %s\n' "$1" >&2; exit 2 ;;
    esac
    # This read-only lookup also runs in dry-run mode; no training code is imported.
    WF_OUTPUT="$("$WF_CONDA" run --no-capture-output -n weightflow python -c '
from pathlib import Path
import sys, yaml
with open(sys.argv[1]) as stream:
    print(Path(yaml.safe_load(stream)["training"]["output"]).expanduser().resolve())
' "$WF_CONFIG")"
}

wf_semantic_paths() {
    case "$1" in
        pilot) WF_CONFIG=Dataset_Creation_v2/configs/multi_positive.yaml; export WEIGHTFLOW_V2_RUN= ;;
        full) WF_CONFIG=Dataset_Creation_v2/configs/multi_positive_full.yaml; export WEIGHTFLOW_V2_RUN=stage_a_full ;;
        train-only) WF_CONFIG=Dataset_Creation_v2/configs/multi_positive_train_only.yaml; export WEIGHTFLOW_V2_RUN=stage_a_train_only ;;
        *) printf 'Unknown semantic corpus: %s\n' "$1" >&2; exit 2 ;;
    esac
    # Custom experiments use the same corpus configuration with a separate run name.
    if [[ $# -ge 2 ]]; then export WEIGHTFLOW_V2_RUN="$2"; fi
    printf 'Semantic output: Dataset_Creation_v2/outputs/%s\n' "$WEIGHTFLOW_V2_RUN" >&2
}
