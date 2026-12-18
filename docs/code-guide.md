# Code guide

WeightFlow-Retrieval has three computational stages, all in the `weightflow` package. Stage A (`weightflow.teachers`) fits image-scoring MLPs for known captions. Stage B (`weightflow.flow`) learns to generate their parameters from text embeddings. Stage C (`weightflow.retrieval`) uses generated MLPs to adjust frozen CLIP scores for new queries. Semantic v2 changes the Stage A supervision and reuses the Stage B/C implementations.

## Start here

Every command is `weightflow GROUP COMMAND`; `weightflow --help` lists them. [`weightflow/cli.py`](../weightflow/cli.py) is only a dispatch table: each command is the `main(argv)` of the module named below, so a module is the place to read and change a command's behavior.

| Task | Command | Main code | Supporting modules |
|---|---|---|---|
| Cache original training features | `teachers extract` | `clip.py` (`extract_features`) | `coco.py` |
| Build original teacher weights | `teachers build` | `teachers/build.py` (`build_single`) | `trainer.py`, `sampling.py`, `losses.py` |
| Mine semantic positives | `teachers mine` | `teachers/mining.py` | `teachers/cli.py` for the run directory and `--steps` |
| Build semantic teachers and optional controls | `teachers build-semantic` | `teachers/build.py` (`build_semantic`) | Original sampling, losses, `mlp.py` and shard serialization |
| Verify or analyze teachers | `teachers verify`, `analyze`, `analyze-semantic` | `teachers/verify.py`, `teachers/analysis.py` | `flow/corpus.py` (loader check) |
| Load eligible teachers for flow training | (used by `flow train`) | `flow/corpus.py` | `flow/preprocessing.py` |
| Train or resume the conditional flow | `flow train` | `flow/train.py` | `flow/models.py`, `flow/matching.py` |
| Evaluate or sample a flow | `flow evaluate`, `flow generate` | `flow/evaluate.py`, `flow/generate.py` | `flow/plots.py` |
| Cache held-out features, audit leakage | `retrieval prepare` | `retrieval/features.py` | `clip.py`, `coco.py` |
| Tune on validation, then evaluate | `retrieval select`, `evaluate`, `controls`, `plots` | `retrieval/select.py`, `evaluate.py`, `plots.py` | `experiment.py`, `metrics.py`, `retriever.py` |
| Retrieve top images | `retrieval retrieve` | `retrieval/retrieve.py` | `retriever.py`, `scoring.py` |
| Validate one flow run end to end | `retrieval validate` | `retrieval/validate.py` | `features.py`, `select.py`, `evaluate.py` |
| Resume a whole experiment | `pipeline original`, `pipeline semantic` | `weightflow/pipeline.py` | Runs the commands above after checking saved state |

Paths are relative to the `weightflow/` package. Configs are in [`configs/`](../configs/): `teachers/`, `flow/` and `retrieval/`. Every config-driven command accepts `--config` and repeatable `--set section.key=value` overrides (values parsed as YAML). Stage READMEs contain full execution commands and results.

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

Use `parameter_spec`, `flatten` and `unflatten` in `weightflow/mlp.py` instead of reconstructing offsets manually. `weightflow/io.py` holds config reading, `--set` overrides, atomic writers and repository-root path resolution used by all three stages.

## Stage A and semantic v2

`teachers/build.py` selects queries, partitions them by associated image, resumes compatible shards and assembles the manifest. One builder serves both variants: `build_single` and `build_semantic` differ in the shard function (`single_shard`, `semantic_shard`) and the supervision they pass. `train_teachers` in `trainer.py` owns the numerical optimization loop. `candidate_pools` reserves evaluation negatives before forming training pools; `step_candidates` draws one optimization batch. `teacher_rng` derives a stream from the seed, caption ID and replica so worker assignment and shard boundaries do not change samples.

The score is `q @ image + alpha * mlp(image)`. The MLP receives only image embeddings. Original teachers use the log-sum-exp `ranking_loss`. Semantic teachers use `weighted_loss` in the same `losses.py`: confidence-weighted cross-entropy over each positive. Both losses return one value per teacher. The optimizer backpropagates their **sum**, which preserves each row's gradient scale as the teacher batch size changes.

V2 mines text neighbors and deduplicates their associated image IDs. It reserves some pseudo-positives for evaluation, excludes every known positive from negative pools, and normalizes confidence over optimization positives. The pilot optionally trains a matched single-positive control beside each semantic teacher with the same negative draws. Full runs omit these controls. Teacher evaluation remains an oracle diagnostic because training includes known positives.

Run fingerprints (`run_id`) digest the config and source artifacts, so a build resumes only from compatible shards. New IDs ignore settings that only choose where a build runs (`device`, `cuda_devices`, `num_threads`); `choose_run_id` still accepts IDs stored under the earlier formula.

Original configs name their storage relative to `Dataset_Creation/` (the commands change into it); semantic configs use repository-relative paths and a run directory chosen with `--output` (defaults: `Dataset_Creation_v2/outputs`, `.../stage_a_full`, `.../stage_a_train_only` for the three shipped configs).

`TeacherCorpus` (`flow/corpus.py`) reads the artifact schema for Stage B: it filters official-split eligibility and iterates shuffled blocks of shards for training, and also loads single shards (`shard`) and fixed samples (`samples`) for probes and evaluation.

## Stage B

`WeightFlow` (`flow/models.py`) wraps a conditional velocity field plus preprocessing buffers. `encode` maps weights into the training representation; `decode` reverses optional PCA, normalization and reference subtraction. The two velocity architectures (`ConditionalMLP`, `ResidualMLP`) remain separate PyTorch modules because their layer names and layouts are stored in checkpoints.

`flow/train.py` handles epochs, gradient accumulation, EMA and resume state. Normalization and optional PCA (`flow/preprocessing.py`) are fitted only to eligible training teachers. `latest.pt` contains the optimizer, scheduler, EMA and random-number states needed to resume (`--resume auto` finds it); `best.pt` stores the selected validation checkpoint. `flow/matching.py` holds the training target and the Euler/RK4 integration.

## Stage C

`Retriever` (`retrieval/retriever.py`) validates that the manifest and checkpoint agree on run ID, parameter specification, reference and encoder. `initial_noise` derives draws from query IDs and the seed; ensemble prefixes remain reproducible across batch sizes. `retrieval/retrieve.py` streams top results for exhaustive retrieval or reranks a CLIP candidate pool. Gallery order breaks exact ties. Candidates outside a reranked pool retain their CLIP order.

`score_gallery` bounds query, network and image chunks. `mlp_scores` (in `mlp.py`) evaluates the same Linear/GELU sequence as Stage A using batched matrix products. `ScoreAccumulator` maintains the state needed to combine replica chunks without materializing the full score cube. It uses population variance for uncertainty aggregation.

The retrieval modules have separate responsibilities:

| Module | Responsibility |
|---|---|
| `scoring.py` | Chunked gallery scoring, streaming top-k, `ScoreAccumulator`, `GalleryIndex` |
| `metrics.py` | Positive ranks, retrieval metrics, diversity, bootstrap and paired confidence intervals (captions clustered by annotated image) |
| `experiment.py` | Run signatures (`signature_ok` accepts old and content-based forms), scoring plans with shared draws, throughput measurement |
| `select.py` | Validation-only sweeps and selection; `alpha_controls` selects independent validation alphas for the original B3/B7 controls |
| `evaluate.py` | Held-out evaluation, and `compare` for the original-versus-semantic comparison |
| `features.py` | Held-out feature cache and the leakage audit |

The comparison functions preserve each experiment's random seed, bootstrap batch size, metric units and output columns. Metrics are percentages in Stage C; some teacher reports use fractions. The original Stage A conservative negative-tie rule differs intentionally from Stage C's gallery-order rule.

## Experiment variants and entry points

| Variant | Teacher manifest | Flow configuration | Retrieval command |
|---|---|---|---|
| Original | `Dataset_Creation/outputs/stage_a_full/manifest.pt` | `configs/flow/residual_flow.yaml` | `retrieval select`, then `retrieval evaluate` |
| Semantic pilot | `Dataset_Creation_v2/outputs/manifest.pt` | Not the full semantic flow's input | `teachers verify`, `analyze-semantic` |
| Semantic full, train + restval | `Dataset_Creation_v2/outputs/stage_a_full/manifest.pt` | Preserved teacher experiment; not the final flow's input | `teachers analyze-semantic --config configs/teachers/multi_positive_full.yaml` |
| Semantic full, train only | `Dataset_Creation_v2/outputs/stage_a_train_only/manifest.pt` | `configs/flow/residual_flow_semantic_full.yaml` | `retrieval evaluate --config configs/retrieval/semantic_full.yaml --compare-with configs/retrieval/retrieval.yaml` |

The completed semantic comparison fixes the original ensemble's checkpoint architecture, eight draws, five Euler steps and log-mean-exp aggregation, then selects alpha independently for B3/B7/B8 on full validation. The comparison mode of `retrieval evaluate` resumes compatible per-seed result files and writes under `Retrieval/outputs/semantic_full/comparison/`.

`weightflow pipeline semantic` runs the whole semantic experiment (`--stage stage-a|stage-a-train-only|stage-b|stage-b-eval|stage-c` for one part), skipping stages whose verified outputs exist. It logs each step under `Dataset_Creation_v2/outputs/stage_a_full/logs/` and writes nothing to tracked documents.

## Making changes

Add scorer layers in `mlp.py` only for a new experiment with new weights. Add losses in `teachers/losses.py`, generation architectures in `flow/models.py`, and retrieval aggregation in `retrieval/scoring.py`. Keep experiment-specific choices in YAML or scoring plans. To add a command, give its module a `main(argv=None)` and register it in `weightflow/cli.py`.

See the [development guide](development.md) before changing parameter ordering, normalization, random streams, ranking rules or resume logic.
