#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

if [[ $# == 0 || ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: evaluate.sh teachers-original [pilot|full]
       evaluate.sh teachers-semantic [pilot|full|train-only]
       evaluate.sh flow deepweightflow|residual_flow|pca_flow|semantic_full|all
       evaluate.sh retrieval original|semantic
Runs diagnostics/evaluation and writes reports to the configured output folders.
Original retrieval includes validation tuning, val/test evaluation and plots.
Semantic retrieval uses the completed fixed protocol and needs original results.
Set WEIGHTFLOW_DRY_RUN=1 to inspect commands without executing experiments.
HELP
    exit 0
fi
[[ $# -le 2 ]] || { printf 'Too many arguments\n' >&2; exit 2; }
case "$1" in
    teachers-original)
        case "${2:-pilot}" in
            pilot) dataset=outputs/stage_a/manifest.pt ;;
            full) dataset=outputs/stage_a_full/manifest.pt ;;
            *) printf 'Expected pilot or full\n' >&2; exit 2 ;;
        esac
        cd -- "$WF_ROOT/Dataset_Creation"
        wf_python scripts/analyze_weight_dataset.py --dataset "$dataset"
        ;;
    teachers-semantic)
        wf_semantic_paths "${2:-pilot}"
        wf_python Dataset_Creation_v2/scripts/analyze_weight_dataset.py --config "$WF_CONFIG"
        ;;
    flow)
        if [[ ${2:-} == all ]]; then
            for model in deepweightflow residual_flow pca_flow semantic_full; do
                bash "$WF_ROOT/scripts/evaluate.sh" flow "$model"
            done
        else
            wf_flow_paths "${2:-}"
            wf_python Weights_Generation/evaluate.py --checkpoint "$WF_OUTPUT/best.pt" \
                --output "$WF_OUTPUT/evaluation"
        fi
        ;;
    retrieval)
        case "${2:-}" in
            original)
                config=Retrieval/configs/retrieval.yaml
                wf_python Retrieval/prepare.py --config "$config"
                wf_python Retrieval/run_ablations.py --config "$config"
                for split in val test; do
                    wf_python Retrieval/evaluate.py --config "$config" --split "$split"
                done
                # The controls compare against ranks saved by test evaluation.
                wf_python Retrieval/compare_controls.py --config "$config"
                for split in val test; do
                    wf_python Retrieval/visualize_results.py --config "$config" --split "$split"
                done
                ;;
            semantic) wf_python Dataset_Creation_v2/scripts/run_full_pipeline.py --stage stage-c ;;
            *) printf 'Expected original or semantic\n' >&2; exit 2 ;;
        esac
        ;;
    *) printf 'Unknown evaluation: %s\n' "$1" >&2; exit 2 ;;
esac
