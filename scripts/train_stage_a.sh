#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

if [[ $# == 0 || ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: train_stage_a.sh original [pilot|full]
       train_stage_a.sh semantic [pilot|full|train-only] [--steps N --run NAME]
Extract/reuse original CLIP features and build/resume teacher shards.
Semantic builds require the original feature cache and full Stage A manifest.
--steps changes updates per teacher; --run selects a separate output directory.
Both options are required together. Existing default experiments are unchanged.
Set WEIGHTFLOW_DRY_RUN=1 to print commands without running them.
HELP
    exit 0
fi
kind="$1"
shift
variant=pilot
if [[ $# -gt 0 && $1 != --* ]]; then variant="$1"; shift; fi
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
if [[ -n "$steps$run_name" ]]; then
    [[ $kind == semantic && $steps =~ ^[1-9][0-9]*$ && $run_name =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || {
        printf 'Use semantic --steps POSITIVE_INTEGER --run NAME together\n' >&2; exit 2;
    }
    [[ $run_name != stage_a_full && $run_name != stage_a_train_only ]] || {
        printf 'Choose a new run name for a changed training budget\n' >&2; exit 2;
    }
fi
case "$kind" in
    original)
        case "$variant" in
            pilot) config=configs/stage_a.yaml ;;
            full) config=configs/stage_a_full.yaml ;;
            *) printf 'Expected pilot or full\n' >&2; exit 2 ;;
        esac
        cd -- "$WF_ROOT/Dataset_Creation"
        wf_python scripts/extract_features.py --config "$config"
        wf_python scripts/build_weight_dataset.py --config "$config"
        ;;
    semantic)
        wf_semantic_paths "$variant"
        args=(Dataset_Creation_v2/scripts/build_weight_dataset.py --config "$WF_CONFIG")
        if [[ -n "$steps" ]]; then
            export WEIGHTFLOW_V2_RUN="$run_name"
            printf 'Custom semantic output: Dataset_Creation_v2/outputs/%s\n' "$run_name" >&2
            args+=(--steps "$steps")
        fi
        # The builder mines/reuses neighbors itself before fitting teachers.
        wf_python "${args[@]}"
        ;;
    *) printf 'Expected original or semantic\n' >&2; exit 2 ;;
esac
