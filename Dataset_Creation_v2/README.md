# Stage A v2 · Multi-positive semantic teachers

Semantic v2 fits four retrieval MLPs per caption with confidence-weighted multi-positive supervision. It reuses the Stage A CLIP feature cache, shared reference, parameter ordering, batched functional forward pass, sampler and Adam settings. The 10,000-query pilot and the final Stage B training corpus use the literal Karpathy train split. A separate preserved full teacher run also includes restval; the [full-scale section](#full-scale-semantic-run) distinguishes these datasets. See the [code guide](../docs/code-guide.md#stage-a-and-semantic-v2) for implementation navigation.

## Code layout

The layout follows the original `Dataset_Creation/` stage:

```text
Dataset_Creation_v2/
├── configs/
├── scripts/                 # Thin command-line entry points
├── src/
│   ├── data/semantic_positives.py
│   ├── training/build.py
│   ├── training/teacher_trainer.py
│   ├── evaluation/analysis.py
│   ├── evaluation/verification.py
│   ├── utils/io.py
│   └── pipeline.py          # Full A/B/C orchestration
├── outputs/                # Existing artifacts, unchanged
└── README.md
```

The MLP, parameter specification, sampling and tensor storage are shared with
original Stage A instead of copied into v2. Numerical teacher optimization lives
in `src/training/teacher_trainer.py`; shard construction lives in `build.py`.
Commands live only in `scripts/`; import reusable functions from the fully qualified
`Dataset_Creation_v2.src` modules. Feature extraction continues to use the original
Stage A cache. The repository-level [Bash launchers](../scripts/README.md) select
the appropriate scripts, configuration and output directory.

## Run

To vary the optimization budget, use the [shorter-run launcher](../scripts/README.md#shorter-semantic-teacher-runs):
`./scripts/train_stage_a.sh semantic pilot --steps 25 --run semantic_pilot_25steps`.
This overrides optimizer updates per teacher and writes to a separate directory.
The Python commands accept the same `--steps` option for matching analysis and verification.
Run both checks with `./scripts/evaluate_stage_a_semantic.sh pilot --steps 25 --run semantic_pilot_25steps`.

From the repository root, use the existing environment. The feature cache and original manifest paths are in [the configuration](configs/multi_positive.yaml). FAISS is required for mining. Each script accepts `--config`.

```bash
conda activate weightflow
python Dataset_Creation_v2/scripts/mine_positives.py
cat Dataset_Creation_v2/outputs/mining.json
python Dataset_Creation_v2/scripts/build_weight_dataset.py
python Dataset_Creation_v2/scripts/analyze_weight_dataset.py
python Dataset_Creation_v2/scripts/verify.py
```

The same commands work with `conda run -n weightflow python ...`. Rerun the builder to verify and skip completed shards and assemble the manifest. Each shard is written atomically, and a lock prevents concurrent builders. For a different configuration, set `WEIGHTFLOW_V2_RUN` to a new name (e.g. `threshold_trial`) for every command to use a separate directory under outputs.

## Mining and supervision

An exact FAISS inner-product index searches the normalized embeddings of 414,113 training captions. For each query, remove its own caption ID, retain the nearest 100 other captions, and deduplicate by image ID using the highest scoring caption. Keep the annotated image and at most nine additional images passing the configured similarity threshold. A seeded draw reserves about 20% of the pseudo-positives per query, keeping at least one for training when any are available. With a threshold, a query can have only its annotated positive. Queries without held-out images contribute to oracle diagnostics only.

The annotated image receives weight 1. Each mined image receives weight exp((similarity − 1) / 0.1). Confidence-weighted cross-entropy uses normalized weights over the annotated and training pseudo-positive images. It rewards allocating probability to every positively weighted image. The teacher input is the image embedding. The ranking score is CLIP cosine plus 0.1 times the MLP output. Both arms use 100 Adam updates, learning rate 0.001 and the original mean-squared parameter penalty toward the shared reference.

Each semantic teacher is paired with a refitted single-positive control from the same reference. Both see precisely the same 128 random and 128 hard negatives at each step. The single-positive control excludes every pseudo-positive from its loss. This avoids the possibility that an archived Stage A teacher saw a held-out pseudo-positive as a negative. The four replicas receive independent negative draws. All exclusions and holdouts are per query.

## Evaluation and storage

All three methods rank the same candidates for a given caption and metric. Each query has 256 reserved negatives, half drawn from CLIP's 1,000 closest eligible training images and half from the remaining gallery. The oracle task adds the annotated training positive. The held-out task adds only the reserved pseudo-positives. Recall@K measures the fraction of these relevant images recovered by K. Average precision uses the full candidate ranking. Negatives precede positives on exact score ties. Metrics average the four independent teacher results within each query, then average queries. The reports store recalls, AP and overlap as fractions. Effective positive count is the inverse sum of squared normalized training confidences.

Diversity uses all six within-query replica pairs and 256 common training-image probes. The report gives weight L2 distance, RMS score difference and top-10 overlap for raw MLP and combined scores. The shared CLIP term cancels in a pairwise score difference, so combined RMS equals 0.1 times raw RMS. CLIP can still change top-10 overlap. Comparison intervals use a paired bootstrap over associated image IDs. Pseudo-positive relevance comes from caption similarity. The metric measures transfer to this mined neighborhood.

The loader-compatible manifest contains training-only normalization, a validation mask grouped by annotated image, valid-teacher mask, and shard entries. `weights` and `weight_residuals` refer to the semantic teachers. Each shard additionally stores `baseline_weights` for the matched controls. Both manifest and shards expose image-ID lists and confidence values in matching order:

| Field | Contents |
|---|---|
| positive_image_ids, training_confidences | Optimization positives and their normalized loss weights |
| semantic_positive_ids, semantic_confidences | Annotated image first, then all selected pseudo-positives, with confidences normalized over the complete set |
| heldout_positive_ids | Pseudo-positives excluded from optimization and negative selection |
| evaluation_negative_ids (shard) | The common negative pool reserved for evaluation |
| neighbors.pt (separate cache) | Source row indices, neighbor caption IDs and cosine similarities, deduplicated image groups and holdout assignments |

Point the Stage B data configuration's weights_path to the v2 manifest to read the semantic teachers. Stage B applies its own eligibility filter to positive image IDs. The internal validation partition groups captions by annotated image. Semantically related images may occur across this partition. Functional diversity and pseudo-positive retrieval alone cannot establish flow modelling quality.

## Completed Stage A v2 results

The completed run contains 10,000 queries, 40,000 semantic teachers, 40,000 matched single-positive controls, and 20,000 held-out pseudo-positive assignments. Mining produced nine pseudo-positive images per query in addition to its annotated image. The existing weights and feature cache were reused; neither training arm was rerun for this evaluation.

All three methods were evaluated on the same query-specific candidates. The oracle task evaluates only the original annotated positive, while the held-out task evaluates only the two reserved pseudo-positives.

| Method | Oracle R@1 / R@5 / R@10 | Held-out R@1 / R@5 / R@10 | Held-out mAP | Held-out positive rank mean / median |
|---|---|---|---:|---:|
| Frozen CLIP | 0.2573 / 0.4702 / 0.5706 | 0.0752 / 0.2230 / 0.3244 | 0.1819 | 49.59 / 27 |
| Matched single-positive | 1.0000 / 1.0000 / 1.0000 | 0.0546 / 0.1693 / 0.2598 | 0.1453 | 51.70 / 34 |
| Multi-positive semantic | 0.9643 / 0.9944 / 0.9981 | 0.0853 / 0.2615 / 0.3804 | 0.2151 | 32.88 / 18 |

Relative to the matched controls, semantic teachers improve held-out Recall@1 by 0.0307 (95% paired image-clustered CI 0.0272–0.0341), Recall@5 by 0.0922 (0.0866–0.0978), Recall@10 by 0.1206 (0.1146–0.1266), and mAP by 0.0698 (0.0662–0.0734). Mean held-out positive rank decreases by 18.83 (95% CI -19.43 to -18.21). Oracle R@1 is 0.9643 versus 1.0 for the matched controls, so the semantic gain comes with a small loss on the original-positive oracle task.

The effective number of weighted positives averages 6.17. Average pairwise weight L2 distance is 0.811 for semantic teachers and 0.541 for controls; mean parameter residual norms to the shared reference are 9.864 and 10.361. Raw function RMS is 0.0247 versus 0.0180; combined-score RMS (including the CLIP term) is 0.00247 versus 0.00180. Same-query top-10 overlap remains high (semantic 0.963 raw / 0.977 combined; single-positive 0.973 / 0.981), indicating that rankings remain nearly identical rather than showing substantial functional diversity. These teacher-level results do not imply improved downstream retrieval from generated weights.

The integrity report confirms all 79 shards and 80,000 teacher vectors, Stage A parameter ordering, finite MLP reconstructions, centered-score equivalence against the original trainer, and compatibility with the unmodified Stage B loader.

### Results and compatibility artifacts

- Stage B `weights_path`: `Dataset_Creation_v2/outputs/manifest.pt`
- [Per-query results](outputs/per_query.csv) and [mean comparison table](outputs/comparison.csv)
- [Mean/median metric summary](outputs/final_metrics.csv)
- [Paired confidence intervals and pooled rank summaries](outputs/analysis.json)
- [Integrity and loader verification](outputs/verification.json)
- [Oracle and held-out retrieval comparison](outputs/retrieval_comparison.png)
- [Weight- and function-space diversity comparison](outputs/teacher_diversity.png)
- [Experiment progress and results](PROGRESS.md)

## Full-scale semantic run

The full-scale Stage A dataset contains 566,747 captions from `train + restval`; Karpathy `val` and `test` are excluded. Integrity verification found that the Stage B loader could use only 56,535 queries because semantic neighborhoods for many train queries included restval images. The final flow therefore uses a separate train-only semantic corpus with all 414,113 train captions and train-image-only positive neighborhoods. The broader dataset remains preserved at `Dataset_Creation_v2/outputs/stage_a_full/manifest.pt`. The verified Stage B input at `Dataset_Creation_v2/outputs/stage_a_train_only/manifest.pt` contains 1,656,452 teachers in 3,237 shards, with all 414,113 queries eligible. Full runs omit matched controls; the original Stage A dataset remains available for comparisons. The train-only builder reused compatible pilot shards after checking supervision, gallery, seed, initialization and query IDs. The broader train + restval run could not reuse that pilot.

The full-scale Stage B configuration preserves the original residual-flow architecture, normalization and six-epoch training budget while pointing at the v2 manifest and a separate output directory. Retrieval uses a separate configuration/output directory and the existing three-seed validation/test procedures.

Run or resume all stages with:

```bash
conda run -n weightflow python Dataset_Creation_v2/scripts/run_full_pipeline.py --stage all
```

The completed Stage B run trained for six epochs on 1,490,812 teachers, with 165,640 validation teachers. `--stage all` checks the existing Stage A/B artifacts and invokes `Retrieval/evaluate_semantic_locked.py` for the final comparison. That command preserves the original ensemble's eight draws, five Euler steps and aggregation, selects alpha for each semantic scorer on validation, reuses compatible original ranks, and writes paired image-clustered intervals under `Retrieval/outputs/semantic_full/comparison/`. The [completed report](../Retrieval/outputs/semantic_full/comparison/REPORT.md) records the results and the limitation that this is a repeated COCO comparative benchmark.

Individual stages `stage-a`, `stage-a-train-only`, `stage-b`, `stage-b-eval` and `stage-c` resume their respective artifacts. Stage C uses the same fixed-protocol comparison whether invoked individually or through `--stage all`. For that comparison alone, run:

```bash
conda run --no-capture-output -n weightflow python Dataset_Creation_v2/scripts/run_full_pipeline.py --stage stage-c
```

Stage A checkpoints each shard; Stage B resumes from `latest.pt`; completed reports are checked before the runner skips them. Full-scale configuration files are [full Stage A](configs/multi_positive_full.yaml), [Stage B train-only corpus](configs/multi_positive_train_only.yaml), [Stage B](../Weights_Generation/configs/residual_flow_semantic_full.yaml), and [Stage C](../Retrieval/configs/semantic_full.yaml). For direct v2 build, mining or verification commands, combine the corresponding `--config` with `WEIGHTFLOW_V2_RUN=stage_a_full` or `WEIGHTFLOW_V2_RUN=stage_a_train_only` so output paths match the runner.
