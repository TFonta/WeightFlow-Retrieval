# WeightFlow-Retrieval

Text-to-image retrieval using neural networks generated from textual queries. Frozen OpenCLIP embeddings condition a flow matching model that generates the parameters of small image-scoring MLPs. Their predictions adjust CLIP cosine scores.

| Stage | Implementation and instructions |
|---|---|
| A · Train query-specific retrieval MLPs and build the weight dataset | [Dataset_Creation](Dataset_Creation/README.md) |
| A v2 · Train semantic multi-positive teachers using the shared Stage A components | [Dataset_Creation_v2](Dataset_Creation_v2/README.md) |
| B · Train conditional flow models in weight space | [Weights_Generation](Weights_Generation/README.md) |
| C · Generate retrieval MLPs, rank images and evaluate retrieval | [Retrieval](Retrieval/README.md) |

Use the `weightflow` Conda environment. For a new installation, the environment specification records the Linux CUDA 12.8 setup used for these experiments.

```bash
conda env create -f Dataset_Creation/environment.yml
conda activate weightflow
```

Dataset paths are configurable in each stage's YAML files. COCO images and Karpathy annotations must be available locally. Follow Stage A, then Stage B, then Stage C to reproduce the pipeline. Generation, retrieval and the real-data tests require the local artifacts produced by the preceding stages.

For code navigation, tensor formats, experiment variants and extension points, see the [code guide](docs/code-guide.md). The [development guide](docs/development.md) covers tests, formatting and compatibility checks. The four stage folders remain the entry points; shared code lives in their existing data, model, training and evaluation modules.

[Bash launchers](scripts/README.md) handle the Conda environment, working directories and checkpoint resume:

```bash
./scripts/test.sh
./scripts/train_stage_a.sh semantic train-only
./scripts/train_stage_b.sh semantic_full
./scripts/evaluate.sh retrieval semantic
WEIGHTFLOW_DRY_RUN=1 ./scripts/pipeline.sh all
```

To retrieve images using the completed semantic model, run from the repository root:

```bash
conda run --no-capture-output -n weightflow python Retrieval/retrieve.py \
  --config Retrieval/configs/semantic_full.yaml \
  --query "A dog running on the beach" --alpha 0.05 --top-k 10
```

This loads the saved Stage B model and cached validation gallery. The explicit `--alpha 0.05` uses the ensemble strength chosen in the completed semantic comparison; the YAML retains its original experiment starting value. See the [v2 instructions](Dataset_Creation_v2/README.md#full-scale-semantic-run) to reproduce or resume the full pipeline.

The repository includes source code, configurations, tests, documentation, numerical reports and figures. Checkpoints, generated network weights, teacher shards, tensor manifests, cached embeddings, logs and the full-dataset per-teacher CSVs are local artifacts excluded through the ignore rules. Stage documentation references their expected local paths. The two committed retrieval `ranks.npz` files contain query IDs, positive-image indices, subset masks and retrieval ranks.

The completed Stage C experiment used the COCO Karpathy 5,000-image test gallery, 25,010 captions and three random seeds. Mean recall was 51.09% for CLIP, 52.37% for an independently tuned fixed mean-teacher MLP and 52.76% for the ensemble of eight generated MLPs. See the retrieval documentation for validation selection, the caption-text overlap audit, uncertainty intervals, compute costs and limitations. [Stage C results](Retrieval/README.md)

The 12-epoch `semantic_train_50_e12` generation run reached **55.40% mean recall** on the tuned validation split, using 32 generated MLPs. This is a validation result, not a held-out test result. See the [detailed validation table](Retrieval/README.md#validation-results-semantic-train-only-runs).

The subsequent semantic v2 comparison reached 54.74% mean recall for the generated ensemble on the same test gallery. Its training corpus and supervision differ from the original experiment. The saved [comparison report](Retrieval/outputs/semantic_full/comparison/REPORT.md) records the protocol and limitations.
