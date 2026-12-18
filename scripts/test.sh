#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

if [[ ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: test.sh [all|stage-a|stage-b|retrieval] [pytest arguments...]
       test.sh verify-semantic [pilot|full|train-only]
Default: all 29 real-data tests. Stage A tests use the original pilot artifacts.
verify-semantic separately checks every shard and writes verification.json;
full corpora are expensive to verify. No substitute datasets are generated.
Set WEIGHTFLOW_DRY_RUN=1 to print the commands.
HELP
    exit 0
fi
suite="${1:-all}"
if [[ $# -gt 0 ]]; then shift; fi
case "$suite" in
    all)
        bash "$WF_ROOT/scripts/test.sh" stage-a "$@"
        wf_python -m pytest -q Weights_Generation/tests Retrieval/tests "$@"
        ;;
    stage-a)
        cd -- "$WF_ROOT/Dataset_Creation"
        wf_python -m pytest -q tests "$@"
        ;;
    stage-b) wf_python -m pytest -q Weights_Generation/tests "$@" ;;
    retrieval) wf_python -m pytest -q Retrieval/tests "$@" ;;
    verify-semantic)
        [[ $# -le 1 ]] || { printf 'Expected one corpus name\n' >&2; exit 2; }
        wf_semantic_paths "${1:-pilot}"
        wf_python Dataset_Creation_v2/scripts/verify.py --config "$WF_CONFIG"
        ;;
    *) printf 'Unknown test suite: %s\n' "$suite" >&2; exit 2 ;;
esac
