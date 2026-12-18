# WeightFlow-Retrieval

Text-to-image retrieval using neural networks generated from textual queries. Frozen OpenCLIP embeddings condition a flow matching model that generates the parameters of small image-scoring MLPs. Their predictions adjust CLIP cosine scores.

| Stage | Package | Instructions |
|---|---|---|
| A · Train query-specific retrieval MLPs (teachers); original single-positive and semantic multi-positive variants | `weightflow.teachers` | [Dataset_Creation](Dataset_Creation/README.md), [Dataset_Creation_v2](Dataset_Creation_v2/README.md) |
| B · Train conditional flow models in weight space | `weightflow.flow` | [Weights_Generation](Weights_Generation/README.md) |
| C · Generate retrieval MLPs, rank images and evaluate retrieval | `weightflow.retrieval` | [Retrieval](Retrieval/README.md) |

All code lives in the installable `weightflow/` package; shared pieces (`io`, `coco`, `clip`, `mlp`) sit at its top level. The four stage folders keep their README results and their `outputs/` artifacts. Their remaining Python files are thin compatibility wrappers that phase 6 of the [refactor plan](docs/refactor_plan.md) deletes.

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
weightflow teachers analyze --dataset Dataset_Creation/outputs/stage_a_full

# Semantic Stage A: --output picks the run directory, --steps shortens the optimization
weightflow teachers build-semantic --config configs/teachers/multi_positive_train_only.yaml
weightflow teachers verify         --config configs/teachers/multi_positive_train_only.yaml

# Stage B: --resume auto continues from <training.output>/latest.pt when it exists
weightflow flow train    --config configs/flow/residual_flow.yaml --resume auto
weightflow flow evaluate --checkpoint Weights_Generation/outputs/residual_flow

# A flow trained on another Stage A run: --set overrides any config value for this run
weightflow flow train --config configs/flow/residual_flow.yaml \
  --set data.weights_path=Dataset_Creation_v2/outputs/stage_a_full/manifest.pt \
  --set training.output=Weights_Generation/outputs/residual_flow_from_stage_a_full

# Stage C: validation-only tuning, then locked held-out evaluation
weightflow retrieval prepare  --config configs/retrieval/retrieval.yaml
weightflow retrieval select   --config configs/retrieval/retrieval.yaml
weightflow retrieval evaluate --config configs/retrieval/retrieval.yaml --split test
weightflow retrieval validate --checkpoint Weights_Generation/outputs/residual_flow   # one flow run, validation only

# Whole experiments
weightflow pipeline original
weightflow pipeline semantic --stage stage-c
```

A directory passed as `--checkpoint` means its `best.pt`. Original Stage A configs name their storage relative to `Dataset_Creation/`; `teachers extract|build` change into it (`--workdir`) after reading the config, so the YAML files are unchanged and existing run fingerprints stay valid. The [Makefile](Makefile) has shortcuts: `make test`, `make original`, `make semantic`, `make semantic-pilot`.

To retrieve images using the completed semantic model:

```bash
weightflow retrieval retrieve --config configs/retrieval/semantic_full.yaml \
  --query "A dog running on the beach" --alpha 0.05 --top-k 10
```

This loads the saved Stage B model and cached validation gallery. The explicit `--alpha 0.05` uses the ensemble strength chosen in the completed semantic comparison; the YAML retains its original experiment starting value. See the [v2 instructions](Dataset_Creation_v2/README.md#full-scale-semantic-run) to reproduce or resume the full pipeline.

For code navigation, tensor formats, experiment variants and extension points, see the [code guide](docs/code-guide.md). The [development guide](docs/development.md) covers tests, formatting and compatibility rules.

The repository includes source code, configurations, tests, documentation, numerical reports and figures. Checkpoints, generated network weights, teacher shards, tensor manifests, cached embeddings, logs and the full-dataset per-teacher CSVs are local artifacts excluded through the ignore rules. Stage documentation references their expected local paths. The two committed retrieval `ranks.npz` files contain query IDs, positive-image indices, subset masks and retrieval ranks.

The completed Stage C experiment used the COCO Karpathy 5,000-image test gallery, 25,010 captions and three random seeds. Mean recall was 51.09% for CLIP, 52.37% for an independently tuned fixed mean-teacher MLP and 52.76% for the ensemble of eight generated MLPs. See the retrieval documentation for validation selection, the caption-text overlap audit, uncertainty intervals, compute costs and limitations. [Stage C results](Retrieval/README.md)

The 12-epoch `semantic_train_50_e12` generation run reached **55.40% mean recall** on the tuned validation split, using 32 generated MLPs. This is a validation result, not a held-out test result. See the [detailed validation table](Retrieval/README.md#validation-results-semantic-train-only-runs).

The subsequent semantic v2 comparison reached 54.74% mean recall for the generated ensemble on the same test gallery. Its training corpus and supervision differ from the original experiment. The saved [comparison report](Retrieval/outputs/semantic_full/comparison/REPORT.md) records the protocol and limitations.
