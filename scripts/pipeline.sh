#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

if [[ $# == 0 || ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: pipeline.sh original|semantic|all
original: original pilot/full teachers, three flows, diagnostics and retrieval.
semantic: semantic pilot plus the resumable full semantic A/B/C runner.
all: original, then semantic, then all real-data tests.
The semantic pipeline requires the original full teacher manifest and retrieval
results. These are already present in the completed workspace; choose all when
reproducing from local COCO inputs without project artifacts.
Set WEIGHTFLOW_DRY_RUN=1 to inspect the top-level commands.
HELP
    exit 0
fi
[[ $# == 1 ]] || { printf 'Expected one pipeline name\n' >&2; exit 2; }
case "$1" in
    original)
        for corpus in pilot full; do
            bash "$WF_ROOT/scripts/train_stage_a.sh" original "$corpus"
            bash "$WF_ROOT/scripts/evaluate.sh" teachers-original "$corpus"
        done
        for model in deepweightflow residual_flow pca_flow; do
            bash "$WF_ROOT/scripts/train_stage_b.sh" "$model"
            bash "$WF_ROOT/scripts/evaluate.sh" flow "$model"
        done
        bash "$WF_ROOT/scripts/evaluate.sh" retrieval original
        ;;
    semantic)
        bash "$WF_ROOT/scripts/train_stage_a.sh" semantic pilot
        bash "$WF_ROOT/scripts/test.sh" verify-semantic pilot
        bash "$WF_ROOT/scripts/evaluate.sh" teachers-semantic pilot
        # Retain the Python runner's provenance checks and completed-stage skips.
        wf_python Dataset_Creation_v2/scripts/run_full_pipeline.py --stage all
        ;;
    all)
        bash "$WF_ROOT/scripts/pipeline.sh" original
        bash "$WF_ROOT/scripts/pipeline.sh" semantic
        bash "$WF_ROOT/scripts/test.sh" all
        ;;
    *) printf 'Expected original, semantic or all\n' >&2; exit 2 ;;
esac
