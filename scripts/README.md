# Bash launchers

Run these scripts from any working directory. They locate the repository, select
the required working directory and execute Python through
`conda run --no-capture-output -n weightflow`. Interactive activation is optional.
Conda must be on `PATH`, or `CONDA_EXE` must point to its executable.

The launchers use the existing YAML configurations and local COCO inputs. They
do not install packages or delete artifacts. Training and evaluation commands
are separate so testing does not trigger a full training run.

## Common commands

From the repository root:

```bash
# Run the 29 real-data regression tests.
./scripts/test.sh

# Build/resume semantic teachers on all literal-train captions.
./scripts/train_stage_a.sh semantic train-only

# Train/resume the semantic flow from its latest.pt, when present.
./scripts/train_stage_b.sh semantic_full

# Evaluate the semantic generator and its retrieval performance.
./scripts/evaluate.sh flow semantic_full
./scripts/evaluate.sh retrieval semantic

# Inspect the complete pipeline without training or writing results.
WEIGHTFLOW_DRY_RUN=1 ./scripts/pipeline.sh all
```

Every launcher accepts `--help`. Training, evaluation and pipeline launchers
print help when no target is supplied. `test.sh` defaults to the complete pytest
suite. Scripts stop on the first failure and propagate a nonzero exit status.

## Training

| Command | Configuration / purpose |
|---|---|
| `train_stage_a.sh original pilot` | Original 1,000-query teacher dataset |
| `train_stage_a.sh original full` | Original full train + restval dataset |
| `train_stage_a.sh semantic pilot` | 10,000 semantic queries with matched controls |
| `train_stage_a.sh semantic full` | Full semantic train + restval dataset |
| `train_stage_a.sh semantic train-only` | Semantic corpus consumed by the final flow |
| `train_stage_b.sh deepweightflow` | Direct conditional MLP flow |
| `train_stage_b.sh residual_flow` | Original FiLM residual flow |
| `train_stage_b.sh pca_flow` | PCA representation flow |
| `train_stage_b.sh semantic_full` | FiLM flow trained on semantic train-only teachers |
| `train_stage_b.sh all` | All four flows, sequentially |
| `train_stage_b_from_stage_a.sh FLOW MANIFEST [RUN_NAME] [--epochs N]` | A selected flow trained on any Stage A manifest |

Prefix commands in the table with `./scripts/`. Original Stage A first reuses or
extracts CLIP features. Semantic Stage A reuses the original feature cache and
full manifest, and its builder mines or loads semantic neighborhoods. The
launcher explicitly sets `WEIGHTFLOW_V2_RUN` for each variant, overriding an
inherited value so the pilot and full runs use the correct output directories.

Stage A resumes at shard boundaries using the existing builder checks. Stage B
reads `training.output` from YAML and adds `--resume <output>/latest.pt` if that
checkpoint exists. Its Python trainer checks configuration and dataset identity;
a completed epoch budget performs no additional optimizer updates. For a new
experiment, select a separate output directory in its configuration. Device,
batch size, seeds and all scientific settings remain in YAML.

To train a flow on a different Stage A output without editing its YAML, pass the
path to that output's `manifest.pt` or the containing directory. The launcher
keeps the flow's configured training settings and writes to a separate directory
named `<flow>_from_<Stage-A-directory>`; an optional run name chooses a different
directory. It resumes that run's `latest.pt` when present:

```bash
./scripts/train_stage_b_from_stage_a.sh residual_flow \
  Dataset_Creation/outputs/stage_a/manifest.pt
./scripts/train_stage_b_from_stage_a.sh semantic_full \
  Dataset_Creation_v2/outputs/semantic_pilot_25steps/manifest.pt pilot_25steps
./scripts/train_stage_b_from_stage_a.sh residual_flow \
  Dataset_Creation_v2/outputs/semantic_train_50steps semantic_train_50 --epochs 12
```

`--epochs` overrides the selected flow's configured epoch budget. Keep the same
budget when resuming an existing run; the checkpoint records the full config.
Use a new run name when changing the epoch count.

## Shorter semantic teacher runs

Stage A counts **optimizer steps per teacher**, not dataset epochs. The existing
semantic runs inherit 100 steps from the original manifest. To try 25 steps on
the pilot while preserving those artifacts:

```bash
./scripts/train_stage_a.sh semantic pilot --steps 25 --run semantic_pilot_25steps
```

This writes to `Dataset_Creation_v2/outputs/semantic_pilot_25steps/`. Repeat the
same command to resume. Use another run name when changing the budget. The
override is recorded in the configuration, manifest and run fingerprint; the
default configuration is unchanged. To verify and evaluate this custom run,
pass the same corpus, step count and run name to the evaluation launcher:

```bash
./scripts/evaluate_stage_a_semantic.sh pilot \
  --steps 25 --run semantic_pilot_25steps

# For the full train-only experiment:
./scripts/evaluate_stage_a_semantic.sh train-only \
  --steps 25 --run semantic_train_25steps
```

The launcher verifies the stored dataset first and stops on failure. Analysis
then writes `comparison.csv`, `analysis.json`, `final_metrics.csv`, per-query
metrics and plots into the same run directory. Existing reports there can be
updated. It requires a completed `manifest.pt`; it does not build the dataset.
It also supports `full` and `WEIGHTFLOW_DRY_RUN=1`.

Fewer steps are an experiment, not evidence that overfitting is fixed. Compare
held-out semantic positives on matched queries/candidates and keep the final
test set out of budget selection. Custom run names currently use one device;
the existing two-GPU dispatch is restricted to the canonical train-only run.

## Evaluation and integrity checks

```bash
./scripts/evaluate.sh teachers-original pilot
./scripts/evaluate.sh teachers-original full
./scripts/evaluate.sh teachers-semantic pilot
./scripts/evaluate.sh teachers-semantic full
./scripts/evaluate.sh teachers-semantic train-only
./scripts/evaluate.sh flow all
./scripts/evaluate.sh retrieval original
./scripts/evaluate.sh retrieval semantic
./scripts/evaluate_stage_b_run.sh \
  Weights_Generation/outputs/residual_flow_from_semantic_train_50
./scripts/evaluate_stage_b_run.sh \
  Weights_Generation/outputs/residual_flow_from_semantic_train_50/latest.pt
./scripts/validate_retrieval_run.sh \
  Weights_Generation/outputs/residual_flow_from_semantic_train_50

./scripts/test.sh verify-semantic pilot
./scripts/test.sh verify-semantic full
./scripts/test.sh verify-semantic train-only
```

Original retrieval performs the data audit, validation tuning, validation/test
evaluation, independently tuned controls and plots. The semantic command runs
the v2 runner's `--stage stage-c`, which resumes the completed fixed-protocol
comparison and requires the original retrieval results. Evaluation writes reports
to the configured experiment folders and can update existing reports. Semantic
verification reads every shard and writes `verification.json`; full-corpus
checks can take substantially longer than pytest.

Use `evaluate_stage_b_run.sh` for a custom Stage B output directory or checkpoint
not listed in the standard flow configurations. It evaluates `best.pt` when given
a run directory; pass a checkpoint file to select a different checkpoint.
Reports default to that run's `evaluation/` directory, which can be overridden
with `--output`. The evaluator verifies the checkpoint's dataset identity.

Use `validate_retrieval_run.sh` to validate retrieval from a specific generation
run. It derives the compatible Stage A manifest from the checkpoint, audits the
pair, tunes retrieval settings on validation, and evaluates validation only.
It uses `best.pt` for a run directory or accepts a specific `.pt` checkpoint.
Results go to `Retrieval/outputs/validation_<run-name>` by default. This command
does not evaluate the test split.

## Tests

```bash
./scripts/test.sh all
./scripts/test.sh stage-a
./scripts/test.sh stage-b
./scripts/test.sh retrieval
./scripts/test.sh retrieval -k streamed -v
```

Extra arguments are forwarded to pytest. Stage A tests run from
`Dataset_Creation/` against the original pilot. Stage B and retrieval tests run
from the repository root. Tests require existing real-data artifacts, including
the saved semantic ranks for comparison tests. Small optimizer correctness tests
use real examples and temporary output directories; no full experiment is
retrained. Full semantic shard verification is separate from `all`.

## Complete pipelines

```bash
./scripts/pipeline.sh original
./scripts/pipeline.sh semantic
./scripts/pipeline.sh all
```

`original` builds/resumes pilot and full teachers, trains/resumes the three
original flows, and runs teacher, flow and retrieval evaluation. `semantic`
builds/verifies/analyzes the semantic pilot, then delegates to the existing
resumable full semantic A/B/C runner, retaining its provenance checks and
completed-stage skips. It requires the original full teacher manifest and
retrieval results. `all` runs original, semantic and finally all pytest suites.
Local COCO images/annotations and the configured pretrained encoder must be
available to reproduce from scratch.

Set `WEIGHTFLOW_DRY_RUN=1` before any launcher to print commands without running
training, evaluation or tests. Flow commands still read YAML in `weightflow` to
resolve the actual output path and inspect whether `latest.pt` exists. The
semantic full runner is shown as one command; its internal decisions remain in
the Python orchestrator. Long runs can be logged with Bash, for example:

```bash
set -o pipefail
./scripts/train_stage_b.sh semantic_full 2>&1 | tee /tmp/weightflow-semantic-training.log
```
