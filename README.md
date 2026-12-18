# WeightFlow-Retrieval

Text-to-image retrieval using neural networks generated from textual queries. Frozen OpenCLIP embeddings condition a flow matching model that generates the parameters of small image-scoring MLPs. Their predictions adjust CLIP cosine scores.

| Stage | Package | Outputs |
|---|---|---|
| A · Train query-specific retrieval MLPs (teachers); original single-positive and semantic multi-positive variants | `weightflow.teachers` | `outputs/teachers/` |
| B · Train conditional flow models in weight space | `weightflow.flow` | `outputs/flow/` |
| C · Generate retrieval MLPs, rank images and evaluate retrieval | `weightflow.retrieval` | `outputs/retrieval/` |

All code lives in the installable `weightflow/` package; shared pieces (`io`, `coco`, `clip`, `mlp`) sit at its top level. Every run writes under the git-ignored `outputs/` folder; config paths are relative to the repository root.

## Setup

```bash
conda env create -f environment.yml    # Linux, CUDA 12.8, as used for the experiments
conda activate weightflow
pip install -e .                       # installs the package and the `weightflow` command
```

COCO images and Karpathy annotations must be available locally; dataset paths are set in the YAML files under [configs/](configs/) (`teachers/`, `flow/`, `retrieval/`). Run everything from the repository root. Generation, retrieval and the real-data tests need the local artifacts produced by the preceding stages.

## Command line

Every stage is one command, `weightflow GROUP COMMAND [options]` (equivalently `python -m weightflow ...`). `weightflow` alone lists the commands and `--help` documents each.

| Group | Commands |
|---|---|
| `teachers` | `extract`, `build`, `analyze` (original); `build-semantic`, `mine`, `verify`, `analyze-semantic` (semantic) |
| `flow` | `train`, `evaluate`, `generate` |
| `retrieval` | `prepare`, `select`, `evaluate`, `controls`, `plots`, `retrieve`, `validate` |
| `pipeline` | `original`, `semantic` (resumable end-to-end runs) |

```bash
# Original Stage A (pilot or full config), then diagnostics
weightflow teachers extract --config configs/teachers/stage_a_full.yaml
weightflow teachers build   --config configs/teachers/stage_a_full.yaml
weightflow teachers analyze --dataset outputs/teachers/stage_a_full

# Semantic Stage A: --output picks the run directory, --steps shortens the optimization
weightflow teachers build-semantic --config configs/teachers/multi_positive_train_only.yaml
weightflow teachers verify         --config configs/teachers/multi_positive_train_only.yaml

# Stage B: --resume auto continues from <training.output>/latest.pt when it exists
weightflow flow train    --config configs/flow/residual_flow.yaml --resume auto
weightflow flow evaluate --checkpoint outputs/flow/residual_flow

# A flow trained on another Stage A run: --set overrides any config value for this run
weightflow flow train --config configs/flow/residual_flow.yaml \
  --set data.weights_path=outputs/teachers/semantic_full/manifest.pt \
  --set training.output=outputs/flow/residual_flow_from_stage_a_full

# Stage C: validation-only tuning, then locked held-out evaluation
weightflow retrieval prepare  --config configs/retrieval/retrieval.yaml
weightflow retrieval select   --config configs/retrieval/retrieval.yaml
weightflow retrieval evaluate --config configs/retrieval/retrieval.yaml --split test
weightflow retrieval validate --checkpoint outputs/flow/residual_flow   # one flow run, validation only

# Whole experiments
weightflow pipeline original
weightflow pipeline semantic --stage stage-c
```

A directory passed as `--checkpoint` means its `best.pt`. The [Makefile](Makefile) has shortcuts: `make test`, `make original`, `make semantic`, `make semantic-pilot`.

After `weightflow pipeline semantic` has finished, retrieve images with the semantic model:

```bash
weightflow retrieval retrieve --config configs/retrieval/semantic_full.yaml \
  --query "A dog running on the beach" --alpha 0.05 --top-k 10
```

This loads the saved Stage B model and cached validation gallery. `--alpha` sets the ensemble strength; the YAML keeps the original experiment's starting value.

For code navigation, tensor formats, experiment variants and extension points, see the [code guide](docs/code-guide.md). The [development guide](docs/development.md) covers tests, formatting and compatibility rules.

Checkpoints, generated network weights, teacher shards, tensor manifests, cached embeddings, reports and logs are local artifacts under `outputs/`, which git ignores.
