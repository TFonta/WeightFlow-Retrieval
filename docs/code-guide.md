# Code guide

WeightFlow-Retrieval has three computational stages. Stage A fits image-scoring MLPs for known captions. Stage B learns to generate their parameters from text embeddings. Stage C uses generated MLPs to adjust frozen CLIP scores for new queries. Semantic v2 changes the Stage A supervision and reuses the Stage B/C implementations.

## Start here

| Task | Main code | Supporting modules |
|---|---|---|
| Cache original training features | `Dataset_Creation/scripts/extract_features.py` | `src/data/features.py` |
| Build original teacher weights | `Dataset_Creation/src/training/build.py` | `teacher_trainer.py`, `src/data/sampling.py` |
| Mine semantic positives | `Dataset_Creation_v2/src/data/semantic_positives.py` | `src/utils/io.py` for configuration and provenance |
| Build semantic teachers and optional controls | `Dataset_Creation_v2/src/training/build.py` | Original Stage A sampling, losses, MLP and serialization |
| Load eligible teachers for flow training | `Weights_Generation/data/weight_dataset.py` | `preprocessing/` |
| Train or resume the conditional flow | `Weights_Generation/train.py` | `models/generator.py`, `flow_matching/` |
| Retrieve top images | `Retrieval/retrieve.py` | `models/generated_retriever.py`, `utils/scoring.py`, `utils/indexing.py` |
| Evaluate several retrieval methods together | `Retrieval/evaluation/experiment.py` | `metrics.py`, `diversity.py`, `protocol.py`, `comparison.py` |
| Resume the full semantic experiment | `Dataset_Creation_v2/scripts/run_full_pipeline.py` | Calls the existing stage commands after checking saved state |

The `src/` paths in the first two rows are relative to `Dataset_Creation/`. Other paths are relative to the repository root. Stage READMEs contain full execution commands and results.

## Data flow and tensor shapes

```mermaid
flowchart LR
    COCO[COCO images and captions] --> CLIP[Frozen CLIP feature cache]
    CLIP --> A[Original or semantic teachers]
    A --> W[Weight shards and manifest]
    W --> B[Conditional flow training]
    B --> C[Generate query-specific MLPs]
    CLIP --> C
    C --> R[Score images and aggregate rankings]
```

`N` is the number of caption queries, `M` the number of fitted teachers per query, `B` a processing batch, `K` the number of generated MLPs, `D` the CLIP embedding width, and `P` the flattened MLP parameter count. The default scorer has `D=512`, hidden widths `[16, 8]`, and `P=8353`.

| Artifact or operation | Layout | Meaning |
|---|---|---|
| Feature cache | images `[I,D]`, queries `[N,D]` | Unit-normalized embeddings, IDs, captions and caption-to-image rows |
| Teacher shard | weights and residuals `[N_shard,M,P]` | Absolute MLP parameters and their differences from a shared `[P]` reference |
| Teacher manifest | query embeddings, partitions, metadata and shard entries | Paths and query ranges; it does not duplicate all sharded weights |
| Parameter specification | ordered names, shapes, offsets and sizes | The serialization contract used by all three stages |
| Batched teacher optimization | parameters `[B,P]`, candidates `[B,C,D]` | One independent parameter row and optimizer state per teacher |
| Flow generation | queries `[B,D]` → weights `[B,K,P]` | Optional PCA and normalization are inverted before returning absolute weights |
| MLP scoring | weights `[B,K,P]` → responses `[B,K,I]` | Shared gallery `[I,D]` or per-query candidates `[B,I,D]` |
| Ensemble scoring | responses `[B,K,I]` → scores `[B,I]` | Mean, maximum, log-mean-exp or uncertainty-penalized mean |

Use `parameter_spec`, `flatten` and `unflatten` in `Dataset_Creation/src/models/parameter_spec.py` instead of reconstructing offsets manually. `Weights_Generation/common.py` exposes these shared utilities to Stages B/C and resolves paths from the repository root. Original Stage A configuration paths are relative to its working directory. V2 scripts resolve source artifacts from the repository root and select their output directory through `WEIGHTFLOW_V2_RUN`.

## Stage A and semantic v2

`build.py` selects queries, partitions them by associated image, resumes compatible shards and assembles the manifest. `train_batch` owns the numerical optimization loop. `candidate_pools` reserves evaluation negatives before forming training pools; `step_candidates` draws one optimization batch. `teacher_rng` derives a stream from the seed, caption ID and replica so worker assignment and shard boundaries do not change samples.

The score is `q @ image + alpha * mlp(image)`. The MLP receives only image embeddings. Original teachers use the log-sum-exp ranking loss. Semantic teachers use `weighted_loss` in the same losses module: confidence-weighted cross-entropy over each positive. Both losses return one value per teacher. The optimizer backpropagates their **sum**, which preserves each row's gradient scale as the teacher batch size changes.

V2 mines text neighbors and deduplicates their associated image IDs. It reserves some pseudo-positives for evaluation, excludes every known positive from negative pools, and normalizes confidence over optimization positives. The pilot optionally trains a matched single-positive control beside each semantic teacher with the same negative draws. Full runs omit these controls. Teacher evaluation remains an oracle diagnostic because training includes known positives.

`WeightDataset` in `src/data/weights.py` exposes individual query/weight pairs and caches the current shard. `TeacherCorpus` in Stage B additionally filters official-split eligibility and iterates shuffled blocks of shards for training. They serve different access patterns and share the same artifact schema.

## Stage B

`WeightFlow` wraps a conditional velocity field plus preprocessing buffers. `encode` maps weights into the training representation; `decode` reverses optional PCA, normalization and reference subtraction. The two velocity architectures remain separate PyTorch modules because their layer names and layouts are stored in checkpoints.

`train.py` handles epochs, gradient accumulation, EMA and resume state. Normalization and optional PCA are fitted only to eligible training teachers. `latest.pt` contains the optimizer, scheduler, EMA and random-number states needed to resume; `best.pt` stores the selected validation checkpoint. See `flow_matching/objectives.py` for the training target and `flow_matching/solvers.py` for Euler/RK4 integration.

## Stage C

`Retriever` validates that the manifest and checkpoint agree on run ID, parameter specification, reference and encoder. `initial_noise` derives draws from query IDs and the seed; ensemble prefixes remain reproducible across batch sizes. `retrieve` streams top results for exhaustive retrieval or reranks a CLIP candidate pool. Gallery order breaks exact ties. Candidates outside a reranked pool retain their CLIP order.

`score_gallery` bounds query, network and image chunks. `mlp_scores` evaluates the same Linear/GELU sequence as Stage A using batched matrix products. `ScoreAccumulator` maintains the state needed to combine replica chunks without materializing the full score cube. It uses population variance for uncertainty aggregation.

The experiment modules have separate responsibilities:

| Module | Responsibility |
|---|---|
| `experiment.py` | Run compatible scoring plans with shared draws; measure synchronized throughput |
| `protocol.py` | Fingerprint configuration/artifacts and construct method-specific scoring plans |
| `metrics.py` | Compute positive ranks and aggregate retrieval metrics |
| `comparison.py` | Paired confidence intervals, clustering captions by annotated image |
| `diversity.py` | Function differences, rank correlations and top-K overlap |
| `alpha_controls.py` | Select independent validation alphas for the original B3/B7 controls |

The comparison functions preserve each experiment's random seed, bootstrap batch size, metric units and output columns. Metrics are percentages in Stage C; some teacher reports use fractions. The original Stage A conservative negative-tie rule differs intentionally from Stage C's gallery-order rule.

## Experiment variants and entry points

| Variant | Teacher manifest | Flow configuration | Retrieval command |
|---|---|---|---|
| Original | `Dataset_Creation/outputs/stage_a_full/manifest.pt` | `Weights_Generation/configs/residual_flow.yaml` | `Retrieval/run_ablations.py`, then `Retrieval/evaluate.py` |
| Semantic pilot | `Dataset_Creation_v2/outputs/manifest.pt` | Not the full semantic flow's input | V2 teacher analysis and verification scripts |
| Semantic full, train + restval | `Dataset_Creation_v2/outputs/stage_a_full/manifest.pt` | Preserved teacher experiment; not the final flow's input | V2 full teacher diagnostics |
| Semantic full, train only | `Dataset_Creation_v2/outputs/stage_a_train_only/manifest.pt` | `Weights_Generation/configs/residual_flow_semantic_full.yaml` | `Retrieval/evaluate_semantic_locked.py` |

The completed semantic comparison fixes the original ensemble's checkpoint architecture, eight draws, five Euler steps and log-mean-exp aggregation, then selects alpha independently for B3/B7/B8 on full validation. `evaluate_semantic_locked.py` resumes compatible per-seed result files. It writes under `Retrieval/outputs/semantic_full/comparison/`.

The v2 pipeline exposes `--stage stage-c` for the completed comparison and invokes the same implementation under `--stage all`. Its command entry points live only in `Dataset_Creation_v2/scripts/`; library imports use `Dataset_Creation_v2.src`. `Retrieval/compare_semantic_full.py` remains a separate historical comparison utility with different input requirements and cache layout; it is not part of the v2 pipeline.

## Making changes

Add scorer layers in `retrieval_mlp.py` only for a new experiment with new weights. Add losses in `training/losses.py`, generation architectures in `Weights_Generation/models/`, and retrieval aggregation in `utils/aggregation.py`. Keep experiment-specific choices in YAML or scoring plans. Reuse shared evaluation modules instead of importing helper functions from CLI scripts.

See the [development guide](development.md) before changing parameter ordering, normalization, random streams, ranking rules or resume logic.
