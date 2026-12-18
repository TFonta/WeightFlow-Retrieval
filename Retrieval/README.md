# Stage C · Text-to-image retrieval with generated MLPs

The [code guide](../docs/code-guide.md#stage-c) explains the retrieval engine and shared evaluation modules. The results below describe the original experiment. The completed semantic v2 comparison uses `weightflow retrieval evaluate --config configs/retrieval/semantic_full.yaml --compare-with configs/retrieval/retrieval.yaml`, [semantic_full.yaml](../configs/retrieval/semantic_full.yaml), and its own [report](outputs/semantic_full/comparison/REPORT.md). It fixes eight MLPs, five Euler steps and log-mean-exp aggregation, while selecting alpha on full validation. For inference with that ensemble, pass `--config configs/retrieval/semantic_full.yaml --alpha 0.05` to `weightflow retrieval retrieve`. The semantic comparison's `selection.json` has per-method plans and is not the `--selection` schema used by the original inference CLI.

The implementation is the `weightflow.retrieval` package: comparison statistics in `metrics.py`, configuration/artifact fingerprints in `experiment.py`. The older `compare_semantic_full.py` command was removed; the comparison mode of `retrieval evaluate` replaces it. See the [experiment variants](../docs/code-guide.md#experiment-variants-and-entry-points) before choosing a runner.

On the MS-COCO Karpathy 5,000-image test gallery, an ensemble of eight text-conditioned MLPs achieved **52.76% mean recall**, compared with **51.09% for CLIP** and **52.37% for a fixed mean-teacher MLP with its own validation-selected residual strength**. The ensemble improved top-ranked retrieval at the cost of more computation and a slightly worse mean positive rank than CLIP. These are held-out retrieval results. Inference uses the query and frozen model artifacts. The annotated positive is consulted for metrics and qualitative examples. [Test results](outputs/experiment/test/summary.csv) · [Independently tuned controls](outputs/experiment/independent_alpha/test_per_seed.csv)

## Retrieve images

Run from the repository root using the existing `weightflow` environment. The saved selection reproduces the reported ensemble. Each hit contains the rank, COCO image ID, image path relative to the configured image root, and score.

```bash
conda activate weightflow

weightflow retrieval retrieve \
    --selection Retrieval/outputs/experiment/selection.json \
    --query "A dog running on the beach" --split test --top-k 10
```

Use `--mode two_stage` to rerank the selected CLIP pool. Pass `--query` multiple times to batch texts or use `--query-id 770337` with `--split test` to reproduce a cached test caption. Noise is keyed by the seed and caption ID, or by a hash of the supplied text for free-form queries. To obtain the exact published draws for a dataset caption, use its ID. Use `--seed`, `--device cpu`, or `--output hits.json` as needed. [Example top 10](outputs/dog_on_beach.json)

To run a specific checkpoint with the initial YAML settings, use the following command.

```bash
weightflow retrieval retrieve \
    --checkpoint Weights_Generation/outputs/pca_flow/best.pt \
    --query "A dog running on the beach" --num-samples 4 --split test --top-k 10
```

## Reproduce the experiment

All commands accept `--config configs/retrieval/retrieval.yaml` (the default) and `--set section.key=value` overrides. The shipped config points to the local Karpathy annotations and COCO images under `~/dataset/COCO`, the full Stage A manifest and the three Stage B best checkpoints. The audit also reads the Stage A training feature cache and the official split list used by Stage B. The evaluated environment has PyTorch 2.8.0+cu128, OpenCLIP 3.2.0 and optional faiss-cpu 1.16.1. The default Torch index runs on CPU or CUDA. [Configuration](configs/retrieval.yaml)

```bash
conda activate weightflow
weightflow retrieval prepare
weightflow retrieval select
weightflow retrieval evaluate --split val
weightflow retrieval evaluate --split test
weightflow retrieval controls
weightflow retrieval plots --split test
python -m pytest tests/test_retrieval.py tests/test_protocol.py tests/test_comparison.py -q
```

With a noninteractive shell, prefix each command with `conda run --no-capture-output -n weightflow python -m`. The existing experiment outputs can be read directly. Preparation reuses compatible held-out feature caches. The selection command reuses completed sweep CSVs that match the configuration and local artifact signature. Evaluation writes to the configured output directory. Set a new `output` path and run preparation there when starting another configuration. Test evaluation requires a matching validation selection.

For a custom Stage B generation run, use
`weightflow retrieval validate --checkpoint <run-directory-or-checkpoint>`. It derives
the compatible Stage A manifest from that checkpoint, tunes and evaluates on
validation only, and writes to a run-specific output directory. It does not run
test evaluation. Results go to `Retrieval/outputs/validation_<run name>` unless `--output` is given.

| Artifact | Contents |
|---|---|
| [Feature caches](outputs/features) | Split-specific normalized image and caption embeddings, image and caption IDs, gallery rows for positives, source paths and encoder provenance |
| [Partition audit](outputs/experiment/audit.json) | Cross-stage ID checks, effective training population and repeated caption-text IDs |
| [Validation sweeps](outputs/experiment/sweeps) and [selection](outputs/experiment/selection.json) | Trials, timings and locked model, solver, aggregation and pool settings |
| [Validation](outputs/experiment/val) and [test](outputs/experiment/test) | Per-seed and summary CSVs, paired comparisons, protocol and one-based per-query ranks in NPZ format |
| [Control comparison](outputs/experiment/independent_alpha) | Separate validation selection of α for the fixed mean-teacher MLP and a single generated MLP |
| [Test figures](outputs/experiment/test/figures) | PNG and PDF plots, qualitative examples and their underlying scores and image IDs |

## Scoring and fitting boundaries

OpenCLIP ViT-B/32 with OpenAI weights produces normalized 512-dimensional features. The generator receives a caption embedding and Gaussian noise. Its Stage B generation API restores the original parameter units using the checkpoint's inverse PCA where applicable, scale, mean and origin. Each `[B, K, 8353]` output reconstructs the Stage A 512 → 16 → 8 → 1 GELU MLPs. Each MLP sees only an image embedding. The retriever loads EMA parameters when available and checks the Stage A run, parameter specification, encoder and reference weights. The initial α of 0.1 comes from the Stage A manifest. [Generator integration](models/generated_retriever.py)

Each head scores an image as `q · z + α f(z)`. The default combines predictions by their arithmetic mean. Other choices are maximum, temperature-scaled log-mean-exp and mean minus β times population standard deviation. An α of zero reproduces CLIP rankings. The scorer generates weights once per query batch and uses batched linear operations across image and network chunks. Standard exhaustive inference streams top results across gallery blocks. Set `query_batch_size`, `image_chunk_size` and `network_chunk_size` to control memory. The Python API also accepts a CPU-resident gallery. The evaluation path keeps per-batch aggregated scores for exact full-gallery ranks and optionally collects individual scores on CPU for selected probes. [Scoring implementation](utils/scoring.py)

Two-stage retrieval uses one common top-M CLIP candidate set per query. Set `retrieval.index` to `torch` or `faiss` for exact inner-product search. Gallery order breaks exact score ties. Results beyond the reranked pool retain their original CLIP order and score. This gives defined ranks for positives outside the pool. Candidate recall measures how often the initial pool contains the positive.

## Evaluation protocol

Validation and test each contain **25,010 captions and 5,000 images**. Each caption has one annotated positive. The ID audit found zero overlap between either held-out split and the Stage A training gallery or caption IDs, and zero overlap between the held-out splits. Stage B trained on 1,490,604 eligible teachers from 372,651 training captions. Its split and training population agree with the checkpoints. B3 uses the mean of 2,040,252 valid teachers from the broader Stage A internal training partition, including eligible Stage A restval examples.

After case folding and collapsing whitespace, 1,080 validation captions and **1,087 test captions** repeat text in the effective Stage B training set. The test report includes a second evaluation of the **23,923 captions with unseen text**, using the same full gallery. On that subset the ensemble reached **54.28%** mean recall and CLIP **52.53%**. The audit covers the project's training data. The pretrained CLIP corpus was outside its scope. [Audit](outputs/experiment/audit.json) · [Subset results](outputs/experiment/test/summary.csv)

Selection used a fixed random sample of 2,048 validation captions and the entire validation gallery. A checkpoint-by-α sweep compared the three available Stage B models, followed by individual sweeps over solver, steps, ensemble size, α and aggregation. A separate sweep compared candidate pools. Each used seeds 42, 43 and 44. For solver, steps, K and pool, trials within 0.10 percentage points of the eligible best mean recall competed on measured latency. The shortlisted ensemble and starting configuration, a single draw and CLIP were evaluated on all validation captions. The locked ensemble reached **53.04%** validation mean recall versus **51.45%** for CLIP. It uses the FiLM residual checkpoint, EMA, eight draws, five Euler steps, α = 0.05 and log-mean-exp temperature 0.1. Exhaustive scoring is primary. The selected reranking pool is 1,000. [Full validation comparison](outputs/experiment/sweeps/full_validation.csv) · [Locked settings](outputs/experiment/selection.json)

The three available checkpoints cover the direct residual-weight flow, FiLM residual architecture and PCA-compressed residual weights. Dedicated absolute-weight, aligned-weight and standalone unconditional checkpoints were unavailable. B6 uses the model's trained null-conditioning branch, which saw zero text embeddings during Stage B training. B5 uses a derangement of text embeddings with the same noise draws and retains the true query for CLIP cosine scoring.

## Validation results: semantic train-only runs

These runs use Stage A train-only semantic generation checkpoints. The table
reports exhaustive retrieval over all 25,010 validation captions and the
5,000-image gallery, averaged over seeds 42, 43 and 44. Because retrieval
settings were selected on this same validation split, these tuned validation
metrics are not an independent estimate of test performance.

| Method | R@1 | R@5 | R@10 | Mean recall | MRR | Median rank | Mean rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| B1 · CLIP | 30.62 | 56.40 | 67.33 | 51.45 | .429 | 4 | 22.87 |
| B8 · `semantic_train_50` (K=8) | 33.09 | 59.49 | 70.97 | 54.52 | .457 | 3 | 19.03 |
| **B8 · `semantic_train_50_e12` (K=32)** | **33.79** | **60.52** | **71.90** | **55.40** | **.464** | **3** | **18.27** |

Both runs selected α = 0.2 and uncertainty aggregation. `semantic_train_50`
used eight generated MLPs and five Euler steps; `semantic_train_50_e12` used
32 generated MLPs and ten Euler steps. See the
[base-run validation summary](outputs/validation_residual_flow_from_semantic_train_50/val/summary.csv),
[selection](outputs/validation_residual_flow_from_semantic_train_50/selection.json),
[e12 validation summary](outputs/validation_residual_flow_from_semantic_train_50_e12/val/summary.csv),
[selection](outputs/validation_residual_flow_from_semantic_train_50_e12/selection.json)
and [audit](outputs/validation_residual_flow_from_semantic_train_50_e12/audit.json).

## Test results

The table gives exhaustive retrieval on all 25,010 test captions, averaged over three seeds. Recall values are percentages. Mean recall is the arithmetic mean of R@1, R@5 and R@10. MRR uses reciprocal one-based ranks. The main comparison uses the ensemble's residual coefficient for the controls. B4 uses one random fixed MLP per seed. B7 uses the first ensemble draw. B9 averages the raw MLP predictions with the cosine term removed.

| Method | R@1 | R@5 | R@10 | Mean recall | MRR | Median rank | Mean rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| B1 · CLIP | 30.43 | 55.97 | 66.87 | 51.09 | .425 | 4 | 24.54 |
| B2 · Reference MLP | 30.43 | 55.95 | 66.87 | 51.08 | .426 | 4 | 24.53 |
| B3 · Fixed mean-teacher MLP | 31.06 | 57.18 | 67.93 | 52.06 | .434 | 4 | 23.31 |
| B4 · Random fixed MLP | 30.42 | 55.99 | 66.87 | 51.09 | .425 | 4 | 24.52 |
| B5 · Shuffled text | 30.74 | 56.48 | 67.40 | 51.54 | .430 | 4 | 24.25 |
| B6 · Trained null condition | 30.93 | 56.87 | 67.64 | 51.82 | .432 | 4 | 23.59 |
| B7 · One generated MLP | 27.68 | 51.81 | 62.60 | 47.36 | .393 | 5 | 38.39 |
| **B8 · Eight generated MLPs** | **32.02** | **57.80** | **68.46** | **52.76** | **.442** | **4** | **25.37** |
| B9 · Raw generated MLP scores | 0.36 | 1.18 | 1.72 | 1.09 | .009 | 4,658 | 3,719.77 |

The ensemble gained **1.67 percentage points** of mean recall over CLIP (95% paired interval **1.39 to 1.95**), **1.22 points** over shuffled conditioning and **0.94 points** over trained null conditioning. Correct conditioning contributes to the gain. The low B9 score shows how strongly this particular ensemble relies on the CLIP similarity term. Compared with CLIP, positive rank improved for 34.14% of caption-seed pairs, tied for 36.95% and worsened for 28.91%. The ensemble's larger mean rank reflects losses farther down the ranking. The 1,000-image candidate pool retained 99.79% of positives and yielded the same aggregate R@1, R@5 and R@10 for B8 as exhaustive scoring in this experiment. [Per-seed results](outputs/experiment/test/per_seed.csv) · [Paired comparisons](outputs/experiment/test/paired.csv)

The secondary controls each selected their own α on full validation. B3 reached **52.37%** test mean recall at α = 0.1, and B7 reached **51.62%** at α = 0.01. The ensemble's advantage over the fixed MLP was **0.39 points** (95% interval **0.17 to 0.62**). Its advantage over the tuned single draw was **1.14 points** (95% interval **0.89 to 1.37**). Intervals use 1,000 paired bootstrap resamples of associated images after averaging the seed-specific hit differences. They describe this gallery and these trained models. [Control selections](outputs/experiment/independent_alpha/selection.json) · [Paired control results](outputs/experiment/independent_alpha/paired.csv)

## Compute, diversity and examples

On an RTX 5090, exhaustive B8 averaged **0.206 ms/query** for weight generation, **0.038 ms/query** for image scoring, **0.247 ms/query** for cached end-to-end retrieval and **0.342 ms/query** starting from raw text. CLIP averaged **0.003** and **0.093 ms/query** for the latter two measurements. These are warm batch-throughput measurements over 64 queries, with cached gallery embeddings on GPU, synchronized timers and the median of three repeats per seed. They exclude loading models and building an index. The test benchmark uses the full-ranking implementation, includes stable top-10 selection and CPU result transfer, and uses FP32 generation/scoring. Peak allocated GPU memory was **795.5 MiB** for B8 including the resident encoder and generator. Across-seed variation and incremental memory are in the summary. [Compute measurements](outputs/experiment/test/summary.csv)

On 128 fixed test captions the ensemble members had average pairwise Spearman correlation **0.884**, top-10 overlap **0.511**, RMS difference of raw MLP outputs **0.416**, and mean per-image score standard deviation **0.0139**. Members broadly agree on gallery order while sharing roughly five of their top ten images. Disagreement measures sensitivity to the generated weights. COCO's single annotated positive per caption limits conclusions about how many other retrieved images are relevant. [Diversity across ensemble sizes](outputs/experiment/test/figures/ranking_diversity.png)

For caption 770337 (a rider in a red helmet on a moped), the ensemble moved the annotated image from rank 2 to rank 1. For caption 162963 (a child about to blow out a candle), it moved the positive from rank 1 to rank 2. Each example includes the ground truth, CLIP, ensemble and all eight members across two pages, with top-five images and scores. The examples were selected to show both directions of change. [Success](outputs/experiment/test/figures/success_1.png) · [Failure](outputs/experiment/test/figures/failure_1.png) · [Full example scores](outputs/experiment/test/figures/examples.csv)

## Verification

The 13 tests use real COCO embeddings and trained checkpoints. They compare inverse preprocessing with an independently decoded ODE endpoint, reconstruct individual Stage A MLP predictions, check the four aggregations and common noise, verify complete CLIP rankings at α = 0, and compare streamed top results with full scores for exhaustive, Torch and FAISS reranking, including the tail. Validation and test metrics were also independently recomputed from all saved rank arrays, and the saved free-text GPU top 10 was reproduced using the streaming CLI. [Tests](tests/test_retrieval.py)
