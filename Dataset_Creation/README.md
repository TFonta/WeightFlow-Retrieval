# Stage A · Query-conditioned retrieval weights

For a map of the implementation and shared code, see the [code guide](../docs/code-guide.md). This folder contains the original ranking-loss teachers; [semantic v2](../Dataset_Creation_v2/README.md) reuses its MLP, sampler, parameter format and loss utilities.

The completed dataset contains **1,000 COCO caption queries × 4 teachers × 8,353 parameters**. Each record pairs a frozen 512-dimensional text embedding with a trained image-scoring MLP. The consolidated artifact is [outputs/stage_a/weights.pt](outputs/stage_a/weights.pt). For a sharded copy, use [manifest.pt](outputs/stage_a/manifest.pt) together with its sibling `shards/` directory. Tensor artifacts live in the workspace and are excluded from Git. Selected analysis summaries, figures and small diagnostic CSVs are tracked.

## Run the pipeline

Run from `Dataset_Creation/`. The `weightflow` environment on this host uses Python 3.11.18, PyTorch 2.8.0 and torchvision 0.23.0 with CUDA 12.8. On a new Linux x86-64 host, create it with `conda env create -f environment.yml`. The environment file pins the installed packages. The pipeline also runs on CPU with `training.device: cpu`. For a CPU-only installation, use the CPU wheels for the same torch and torchvision versions and omit the CUDA runtime packages.

Set `dataset.annotations` to the Karpathy `dataset_coco.json` and `dataset.image_root` to the parent of `train2014/` and `val2014/`. The extractor also reads `train2014.zip` and `val2014.zip` directly. Both paths default to the COCO installation under `~/dataset/COCO`. The Karpathy labels determine membership independently of the 2014 folder names. The full standard training pool includes `train` and `restval`. Set `include_restval: false` for the literal `train` label alone. The prepared cache contains 113,287 images and 566,747 captions. [Karpathy COCO split annotations](https://cs.stanford.edu/people/karpathy/deepimagesent/) · [COCO downloads](https://cocodataset.org/#download)

```bash
conda activate weightflow
python scripts/extract_features.py --config configs/stage_a.yaml
python scripts/build_weight_dataset.py --config configs/stage_a.yaml
python scripts/analyze_weight_dataset.py --dataset outputs/stage_a/weights.pt
python -m pytest -q
```

With a noninteractive shell, use the same working directory and prefix each command with `conda run -n weightflow`.

```bash
conda run -n weightflow python scripts/extract_features.py --config configs/stage_a.yaml
conda run -n weightflow python scripts/build_weight_dataset.py --config configs/stage_a.yaml
conda run -n weightflow python scripts/analyze_weight_dataset.py --dataset outputs/stage_a/manifest.pt
conda run -n weightflow python -m pytest tests -q --config configs/stage_a.yaml
```

## From captions to weights

[configs/stage_a.yaml](configs/stage_a.yaml) controls data paths, the encoder, extraction batch size, seed, query count, architecture, optimizer settings, negative counts, evaluation candidates, parallel teacher count and shard size. Paths are relative to the working directory. Setting `dataset.max_queries` to `null` selects all training captions.

1. Feature extraction runs frozen OpenCLIP inference. The default loader verifies and reuses the official OpenAI ViT-B/32 checkpoint in `~/.cache/clip`. Other pretrained tags use the OpenCLIP model factory. CUDA inference uses autocast. Both modalities are normalized and saved as float32. The cache includes the original captions, Karpathy sentence IDs, COCO image IDs, caption-to-image row indices and encoder provenance. [OpenCLIP OpenAI checkpoint loader](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip/openai.py)
2. Construction draws caption IDs uniformly without replacement using the configured seed. All teachers share one MLP reference. The default MLP has two GELU hidden layers of widths 16 and 8. Its input is the image embedding alone. A teacher scores an image as `q @ z + alpha * mlp(z)`. For explicit additional relevance labels, point `dataset.relevance` to a JSON object mapping string sentence IDs to lists of integer COCO image IDs. The associated image is always included. Additional positives for selected queries must belong to the cached training pool.
3. For each query, reserve the evaluation candidates first. By default, draw 128 negatives from the 1,000 nearest eligible CLIP neighbors and another 128 uniformly from the remaining eligible images. From the remaining pool, each optimization step draws 128 hard negatives from the nearest 1,000 and 128 uniform negatives from outside that pool. All draws exclude known positives and duplicates. Unannotated candidates can still be relevant. Evaluation includes every known positive. During optimization, `max_positives_per_step` optionally caps a uniformly sampled positive subset.
4. Train independent teachers in batches of 32 with `torch.func.functional_call` and `vmap`. A row in the `[B, P]` parameter tensor holds one MLP. Summing per-row losses preserves each teacher's gradient scale and Adam keeps per-coordinate moments. Each step minimizes the difference of the all-candidate and positive-only log-sum-exp values at temperature 0.07, plus the mean squared distance to the reference times 0.001. At the defaults, each teacher takes 100 Adam steps at learning rate 0.001 and uses a residual coefficient of 0.1. Each (seed, sentence ID, replica) has its own sampling stream. `resample_each_epoch` refreshes samples at every optimization step. Optional Gaussian initialization noise uses the same teacher-specific stream.
5. The builder assigns all selected captions of one associated COCO image to the same weight partition. It computes per-parameter means and population standard deviations over valid training teachers exclusively. Here the partitions contain 900 and 100 queries, or 3,600 and 400 teachers.

### Incremental runs

The full run covers all 566,747 Karpathy training captions. It uses the same feature cache and trains four teachers per caption for 100 steps. Two GPU workers wrote disjoint shards of up to 128 queries, each optimizing up to 128 independent teachers per batch. All 2,266,988 teachers passed the numerical validity checks. The grouped weight partitions contain 510,063 training queries and 56,684 validation queries. The 4,428 shards and their [manifest](outputs/stage_a_full/manifest.pt) occupy 163.41 GB together. Load the manifest with `WeightDataset`. To reproduce the run from `Dataset_Creation/`, use the commands below.

```bash
conda run -n weightflow python scripts/build_weight_dataset.py --config configs/stage_a_full.yaml
conda run -n weightflow python -m pytest tests -q --config configs/stage_a_full.yaml
conda run -n weightflow python scripts/analyze_weight_dataset.py --dataset outputs/stage_a_full/manifest.pt
```

Completed query shards are saved by atomic rename. Rerunning the build command reuses compatible shards and retrains the unfinished shard from its deterministic starting point. A file lock excludes simultaneous writers. Run fingerprints include the configuration, feature-file digest, relevance annotations, reference weights and runtime information. Use a new `storage.directory` for changed experiments. When changing the encoder or source split, also select a new `storage.features` path. Choosing `storage.consolidate: false` produces only the sharded form and avoids materializing all weights together. Analysis and the PyTorch Dataset accept either form. Images must fit on the selected training device for exact cosine mining.

## Loading the dataset

```python
from src.data.weights import WeightDataset

train = WeightDataset("outputs/stage_a/manifest.pt", partition="train",
                      residual=True, normalize=True)
query_embedding, normalized_residual = train[0]
```

The defaults return unnormalized absolute weights from valid training teachers. `partition` accepts `train`, `validation` and `all`. For a normalized residual, multiply by `normalization["std"].clamp_min(1e-8)`, add `normalization["weight_residuals_mean"]`, then add the reference to recover the absolute parameters.

| Consolidated tensor or field | Layout and meaning |
| --- | --- |
| `query_embeddings`, `query_ids`, `captions` | `[N,D]` unit text vectors, sentence IDs and original query text |
| `weights`, `weight_residuals` | Two float32 tensors of shape `[N,M,P]`, absolute parameters and differences from the reference |
| `reference_weights`, `parameter_spec` | Shared `[P]` reference and ordered names, shapes, offsets and sizes |
| `teacher_valid_mask`, `validation_mask` | `[N,M]` numerical validity and `[N]` query partition membership |
| `associated_image_ids`, `positive_image_ids` | Primary annotated COCO ID and complete positive ID list per query |
| `evaluation_negative_ids`, `probe_image_ids` | Held-out candidate IDs per query and the common probe image IDs |
| `normalization`, `metadata` | Training-only moments and count, run settings, fingerprint and encoder provenance |
| `diagnostics`, `batch_resources` | Per-teacher loss histories, ranks, losses, norms, raw probe responses and CLIP scores, plus batch optimization times and peak allocated GPU memory |

To reconstruct a teacher for scoring, use the saved architecture and parameter specification.

```python
from src.models.parameter_spec import unflatten
from src.models.retrieval_mlp import RetrievalMLP
from src.utils.io import load_tensor

data = load_tensor("outputs/stage_a/weights.pt")
teacher = data["metadata"]["config"]["teacher"]
model = RetrievalMLP(data["query_embeddings"].shape[-1], teacher["hidden_dims"]).eval()
model.load_state_dict(unflatten(data["weights"][0, 0], data["parameter_spec"]))
# z contains L2-normalized image embeddings from the same encoder.
# scores = z @ data["query_embeddings"][0] + teacher["alpha"] * model(z)
```

## Measured oracle diagnostics

The teachers saw the annotated positive during optimization. These measurements quantify recovery of that positive among 256 held-out negatives. CLIP and the four teachers for each query use identical candidates. Recall@K counts a hit when the best positive ranks within K. Negative ties count ahead of that positive. The internal validation partition holds out queries for a subsequent weight model. Its teachers also saw their own positives.

| System, all 1,000 queries | Recall@1 | Recall@5 | Recall@10 | Mean positive rank | Median rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen CLIP | 20.9% | 41.2% | 49.8% | 33.851 | 11 |
| Query-specific teachers | 100% | 100% | 100% | 1.000 | 1 |

All 4,000 teachers passed the finite-weights, training-loss, evaluation-loss and probe-response checks. The numerical failure rate and the fraction with worsened positive rank were both 0%. Mean final regularized training loss was 0.1918. The held-out ranking loss averaged 4.6862 for CLIP and 0.1838 for teachers. Mean weight and residual L2 norms were 10.8928 and 10.4156. The synchronized optimization loops took 22.47 seconds in total on one RTX 5090. Peak allocated PyTorch GPU memory during those loops was 276.5 MiB, including resident image embeddings. Feature extraction, pool construction, evaluation, and disk I/O are outside the optimization timer.

The 6,000 valid within-query pairs had mean weight L2 distance 0.4960 and mean RMS difference in raw MLP responses of 0.01813 on 256 shared training-image probes. Their full residual-score rankings had mean Spearman correlation 0.99952 and mean top-10 overlap 98.16%. The probe is shared across queries and can intersect optimization images. This experiment measured variation between fitted functions and found very similar rankings. The measurements do not identify separate semantic interpretations.

The analysis directory contains [machine-readable results](outputs/stage_a/analysis/summary.json), individual teacher and pair CSVs, and five plots covering training curves, absolute and residual weight distributions, weight PCA, recall and functional diversity. PCA is fitted on sampled valid training weights. Spearman uses average ranks for ties, and undefined correlations are excluded from its mean. Top-K overlap is the intersection size divided by K.

### Verification

Run the pytest command after extraction and construction. The five tests read the real cache and trained shards. They check unit norms, partition isolation, normalization statistics, negative sampling, multi-positive loss, and agreement between batched Adam and separate scalar MLPs on identical candidates. They also reconstruct teacher scores, ranks and losses, and compare consolidated tensors with the shards.

For the delivered run, a separate check matched every cached image and caption ID against the original Karpathy training records in order. A GPU resume check reused 31 shards and reproduced the last 32 teachers' weights and diagnostics exactly. Both storage forms produced identical analysis summaries. The delivered `weights.pt` is 281,561,105 bytes with SHA-256 `cdc6708afe9047115cfe3d750eeccd4033e4b309e43a38a6f670f189034d2549`.
