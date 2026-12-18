#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

if [[ $# == 0 || ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: train_stage_b_from_stage_a.sh FLOW STAGE_A_MANIFEST_OR_DIR [RUN_NAME] [--epochs N]
Train a flow using the selected Stage A manifest.pt or its containing directory.
FLOW is deepweightflow, residual_flow, pca_flow or semantic_full.
The output defaults to Weights_Generation/outputs/<flow>_from_<Stage-A-directory>.
RUN_NAME selects a separate output directory under Weights_Generation/outputs.
--epochs overrides the epoch budget in the selected flow configuration.
Existing runs resume from latest.pt. WEIGHTFLOW_DRY_RUN=1 prints the command.
HELP
    exit 0
fi

[[ $# -ge 2 ]] || {
    printf 'Expected a flow and Stage A manifest or directory\n' >&2
    exit 2
}

flow="$1"
stage_a_manifest="${2%/}"
shift 2
if [[ -d "$stage_a_manifest" ]]; then
    stage_a_manifest="$stage_a_manifest/manifest.pt"
fi
run_name=
epochs=
while [[ $# -gt 0 ]]; do
    case "$1" in
        --epochs)
            [[ $# -ge 2 && -z "$epochs" ]] || {
                printf 'Expected one value for --epochs\n' >&2
                exit 2
            }
            [[ $2 =~ ^[1-9][0-9]*$ ]] || {
                printf '%s\n' '--epochs must be a positive integer' >&2
                exit 2
            }
            epochs="$2"
            shift 2
            ;;
        -*)
            printf 'Unknown option: %s\n' "$1" >&2
            exit 2
            ;;
        *)
            [[ -z "$run_name" ]] || {
                printf 'Only one run name may be specified\n' >&2
                exit 2
            }
            run_name="$1"
            shift
            ;;
    esac
done
run_name="${run_name:-$(basename -- "$(dirname -- "$stage_a_manifest")")}"
[[ $run_name =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || {
    printf 'Run name must contain only letters, numbers, dots, underscores or hyphens\n' >&2
    exit 2
}

wf_flow_paths "$flow"
WF_OUTPUT="$WF_ROOT/Weights_Generation/outputs/${flow}_from_${run_name}"
printf 'Stage A manifest: %s\nStage B output: %s\n' "$stage_a_manifest" "$WF_OUTPUT" >&2
if [[ -n "$epochs" ]]; then
    printf 'Stage B epochs: %s\n' "$epochs" >&2
fi
tmp_config="$(mktemp "${TMPDIR:-/tmp}/weightflow-stage-b.XXXXXX")"
trap 'rm -f -- "$tmp_config"' EXIT

"$WF_CONDA" run --no-capture-output -n weightflow python -c '
from pathlib import Path
import sys
import yaml

config_path, manifest_path, output_path, destination, dry_run, epochs = sys.argv[1:]
manifest = Path(manifest_path).expanduser().resolve()
if dry_run != "1" and not manifest.is_file():
    raise FileNotFoundError(f"Stage A manifest does not exist: {manifest}")

with Path(config_path).open() as stream:
    config = yaml.safe_load(stream)
config["data"]["weights_path"] = str(manifest)
config["training"]["output"] = str(Path(output_path).resolve())
if epochs:
    config["training"]["epochs"] = int(epochs)
with Path(destination).open("w") as stream:
    yaml.safe_dump(config, stream, sort_keys=False)
' "$WF_CONFIG" "$stage_a_manifest" "$WF_OUTPUT" "$tmp_config" "${WEIGHTFLOW_DRY_RUN:-0}" "$epochs"

args=(Weights_Generation/train.py --config "$tmp_config")
if [[ -f "$WF_OUTPUT/latest.pt" ]]; then
    args+=(--resume "$WF_OUTPUT/latest.pt")
fi
wf_python "${args[@]}"
