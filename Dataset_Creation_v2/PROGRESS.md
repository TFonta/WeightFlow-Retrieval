# Full-scale v2 pipeline status

This file preserves the historical experiment log. Root-level command paths below
describe commands used at the time and are no longer supported. Use the current
[`scripts/` commands](README.md#run) or [Bash launchers](../scripts/README.md).

## Completed

The train-only corpus passed verification across 3,237 shards and 1,656,452 teachers. Stage B finished six epochs. Stage C evaluated all seven methods and all three seeds on the validation and test galleries. All 84 per-seed result rows were checked against the saved ranks. The eight-MLP semantic ensemble reached 54.74% test mean recall, 1.26 percentage points above its independently tuned fixed semantic teacher and 1.98 points above the original ensemble. [Final comparison](../Retrieval/outputs/semantic_full/comparison/REPORT.md)

## Status before the final resume

**The full 566,747-query Stage A semantic dataset is built and integrity-verified.** Its 2,266,988 teachers occupy `Dataset_Creation_v2/outputs/stage_a_full/manifest.pt`; all 4,428 shards passed integrity checks. The Stage B loader found only 56,535 eligible semantic queries because many train queries have semantic positives in restval. Per user decision, a separate train-only semantic corpus is now being prepared for Stage B; it will use all 414,113 train captions and mine positives only among train images. The verified full dataset remains preserved unchanged.

- Configuration: `Dataset_Creation_v2/configs/multi_positive_full.yaml`
- Output directory: `Dataset_Creation_v2/outputs/stage_a_full/`
- Full semantic manifest: `Dataset_Creation_v2/outputs/stage_a_full/manifest.pt`
- Expected leakage-safe Stage B manifest: `Dataset_Creation_v2/outputs/stage_a_train_only/manifest.pt`
- Launch command: `WEIGHTFLOW_V2_RUN=stage_a_full conda run -n weightflow python Dataset_Creation_v2/build_weight_dataset.py --config Dataset_Creation_v2/configs/multi_positive_full.yaml`
- The builder mines the full neighborhood cache, then writes atomic 128-query shards and resumes by validating existing shards.
- The full exact FAISS neighborhood search completed and persisted `mining.json` plus `neighbors.pt`. All 4,428 of 4,428 shards and the 1.38 GB manifest are now present (148 GB total Stage A output). The original builder completed all 566,747 queries; the master runner is rescanning the validated shards for final manifest metadata without retraining them.
- The resumable all-stage orchestrator is also running under `conda run -n weightflow python Dataset_Creation_v2/run_full_pipeline.py --stage all`. It is waiting for the active builder lock, then will reassemble/validate Stage A and proceed through Stage B and Stage C without overwriting original outputs.
- The new full config disables matched-control training; the original full single-positive dataset is already present at `Dataset_Creation/outputs/stage_a_full/manifest.pt`.
- The 10k pilot is preserved in `Dataset_Creation_v2/outputs/`. Its selected query set was drawn from train-only rows, so it is not being reused for the expanded train+restval selection.
- Per user decision, Stage B uses a separate train-only corpus configured by `Dataset_Creation_v2/configs/multi_positive_train_only.yaml`; it will mine among train captions/images only, covering 414,113 queries. Both Stage B configs now point to `outputs/stage_a_train_only/manifest.pt`; the full 566,747-query dataset remains unchanged.
- Resumed command: `conda run -n weightflow python Dataset_Creation_v2/run_full_pipeline.py --stage all`. The orchestrator is completing full-dataset diagnostics first, then it will build and verify the train-only corpus before Stage B.
- Planning estimate: the pilot's first-to-last shard timestamps span about 3.6 minutes per 10,000 paired queries. Linear scaling gives roughly 3.4 hours at that rate; with controls disabled, teacher compute should be lower. Full FAISS mining adds an uncertain CPU cost. Storage estimate is about 220 GB, against 1.7 TiB available at launch.
- Stage B's existing `TeacherCorpus` excludes all 152,634 restval queries/teachers as official validation-split data. It will fit preprocessing only on the remaining eligible train teachers, then use its existing image-grouped 90/10 training/validation mask. The loader's original-dataset eligibility probe reports 414,113 eligible queries; exact v2 train/validation teacher counts will be recorded after Stage A validation.

**Pending:** full-dataset teacher diagnostics; build and validate the 414,113-query train-only Stage B corpus; fresh semantic Stage B training/evaluation; validation-only retrieval selection; Karpathy val/test evaluation; image-clustered paired comparison and final report. Full-dataset integrity checks passed; Stage B and Stage C have not started.

# Stage A v2 pilot progress

## Status

Stage A v2 is complete. It used the existing Stage A feature cache and reference, trained no new flow model, and did not regenerate or modify the original Stage A dataset. The 10,000-query run produced 40,000 multi-positive teachers and 40,000 matched single-positive controls in 79 shards. All queries have two held-out semantic positive assignments (20,000 total).

Mining reused the cached neighborhoods of nine pseudo-positive images per query, in addition to the annotated positive. The pseudo-positive similarity range was 0.485–1.000, with median 0.903. The selected pseudo-positive set and its held-out split are cached in `outputs/neighbors.pt`.

## Validation and evaluation

`conda run -n weightflow python Dataset_Creation_v2/verify.py` passed. The verification covered complete shard coverage, all stored vectors and reconstructed MLPs, Stage A parameter ordering, positive/held-out/evaluation-negative disjointness, the matched-control centered-score comparison, and loading every semantic shard through the existing Stage B loader.

The saved teachers were evaluated on the same per-query candidate sets and annotations for frozen CLIP, matched single-positive teachers, and multi-positive semantic teachers. Oracle evaluation ranks only the original annotated positive; held-out evaluation ranks only the two reserved pseudo-positives. Paired intervals use 2,000 bootstrap resamples clustered by associated image.

| Method | Oracle R@1 | Oracle R@5 | Oracle R@10 | Held-out R@1 | Held-out R@5 | Held-out R@10 | Held-out mAP | Held-out rank mean / median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen CLIP | 0.2573 | 0.4702 | 0.5706 | 0.0752 | 0.2230 | 0.3244 | 0.1819 | 49.59 / 27 |
| Matched single-positive | 1.0000 | 1.0000 | 1.0000 | 0.0546 | 0.1693 | 0.2598 | 0.1453 | 51.70 / 34 |
| Multi-positive semantic | 0.9643 | 0.9944 | 0.9981 | 0.0853 | 0.2615 | 0.3804 | 0.2151 | 32.88 / 18 |

Semantic minus matched single-positive held-out deltas (95% image-clustered CI) were +0.0307 [0.0272, 0.0341] for R@1, +0.0922 [0.0866, 0.0978] for R@5, +0.1206 [0.1146, 0.1266] for R@10, and +0.0698 [0.0662, 0.0734] for mAP. Mean held-out positive rank improved by 18.83 positions (delta -18.83 [-19.43, -18.21]). These results indicate improved held-out semantic retrieval over the matched control, alongside a small oracle accuracy tradeoff.

The effective number of weighted training positives averaged 6.17 (median 6.60). Mean pairwise weight L2 distance was 0.811 for semantic teachers and 0.541 for controls; mean parameter residual norms to the shared reference were 9.864 and 10.361, respectively. Raw function-score RMS was 0.0247 versus 0.0180; after adding the CLIP similarity term it was 0.00247 versus 0.00180. Within-query top-10 overlap remained high: 0.963 raw / 0.977 combined for semantic teachers and 0.973 / 0.981 for controls. The rankings therefore remain nearly identical despite modestly greater functional variation; this is not evidence about downstream generated-weight retrieval.

## Final artifacts

- Stage B semantic teacher manifest: `outputs/manifest.pt`
- Per-query metrics: `outputs/per_query.csv`
- Mean comparison table: `outputs/comparison.csv`
- Per-metric mean, median, standard deviation, and query count: `outputs/final_metrics.csv`
- Paired comparisons, confidence intervals, and pooled rank summaries: `outputs/analysis.json`
- Integrity and Stage B compatibility results: `outputs/verification.json`
- Retrieval comparison plot: `outputs/retrieval_comparison.png`
- Teacher diversity plot: `outputs/teacher_diversity.png`

The v2 manifest can be passed as `weights_path` to the existing Stage B loader. The loader required no modification. These teacher diagnostics do not establish that a flow model trained on the dataset will improve downstream retrieval.

## Resumed full comparison

Host process inspection found no active pipeline. Confirmed the validated full manifest and 4,428 shards. The separate train-only manifest and semantic flow checkpoint were absent. Started `conda run -n weightflow python Dataset_Creation_v2/run_full_pipeline.py --stage stage-a` to complete the missing full diagnostics. The train-only builder can divide independent shards across the two RTX 5090s and reuse pilot semantic teachers when their query rows, input gallery, mining assignments and training settings match. Stage C's full run now locks the historical integration, aggregation and network counts, tuning only alpha. The joint unseen-text cohort excludes captions repeated in either generator's training set.

Full diagnostics completed across 566,747 queries. Semantic teachers recovered 35.52% of held-out pseudo-positives in their top ten versus 29.23% for frozen CLIP, with mAP 0.19865 versus 0.16369. Oracle annotated-positive R@1 was 95.91%. These are query-specific teacher results on reserved candidates. The comparison and per-query rows are in outputs/stage_a_full/. The new flow's downstream retrieval performance is pending.

- 2026-12-15T13:40:27.502844+00:00 — Started stage_a_train_only_build. Command: `WEIGHTFLOW_V2_RUN=stage_a_train_only conda run -n weightflow python /home/tomaso-fontanini/projects/WeightFlow-Retrieval/Dataset_Creation_v2/build_weight_dataset.py --config /home/tomaso-fontanini/projects/WeightFlow-Retrieval/Dataset_Creation_v2/configs/multi_positive_train_only.yaml`. Log: `Dataset_Creation_v2/outputs/stage_a_full/logs/stage_a_train_only_build.log`.
- 2026-12-15T13:45:27.504191+00:00 — 0 train-only shards saved.
- 2026-12-15T13:50:27.504655+00:00 — 224 train-only shards saved.
- 2026-12-15T13:55:27.505312+00:00 — 572 train-only shards saved.
- 2026-12-15T14:00:27.506200+00:00 — 920 train-only shards saved.
- 2026-12-15T14:05:27.509715+00:00 — 1268 train-only shards saved.
- 2026-12-15T14:10:27.511046+00:00 — 1614 train-only shards saved.
- 2026-12-15T14:15:27.512720+00:00 — 1965 train-only shards saved.
- 2026-12-15T14:20:27.514146+00:00 — 2314 train-only shards saved.
- 2026-12-15T14:25:27.516194+00:00 — 2661 train-only shards saved.
- 2026-12-15T14:30:27.518484+00:00 — 3009 train-only shards saved.
- 2026-12-15T14:35:15.284362+00:00 — Completed stage_a_train_only_build.

- 2026-12-15T14:35:15.285004+00:00 — Started stage_a_train_only_verify. Command: `WEIGHTFLOW_V2_RUN=stage_a_train_only conda run -n weightflow python /home/tomaso-fontanini/projects/WeightFlow-Retrieval/Dataset_Creation_v2/verify.py --config /home/tomaso-fontanini/projects/WeightFlow-Retrieval/Dataset_Creation_v2/configs/multi_positive_train_only.yaml`. Log: `Dataset_Creation_v2/outputs/stage_a_full/logs/stage_a_train_only_verify.log`.
- 2026-12-15T14:37:13.665011+00:00 — Completed stage_a_train_only_verify.

- 2026-12-15T14:37:21.653914+00:00 — Started stage_b_train. Command: `conda run -n weightflow python /home/tomaso-fontanini/projects/WeightFlow-Retrieval/Weights_Generation/train.py --config /home/tomaso-fontanini/projects/WeightFlow-Retrieval/Weights_Generation/configs/residual_flow_semantic_full.yaml`. Log: `Dataset_Creation_v2/outputs/stage_a_full/logs/stage_b_train.log`.
- 2026-12-15T14:42:21.661139+00:00 — 4 completed epochs.
- 2026-12-15T14:44:36.784150+00:00 — Completed stage_b_train.

- 2026-12-15T14:44:36.947615+00:00 — Started stage_b_evaluate. Command: `conda run -n weightflow python /home/tomaso-fontanini/projects/WeightFlow-Retrieval/Weights_Generation/evaluate.py --checkpoint /home/tomaso-fontanini/projects/WeightFlow-Retrieval/Weights_Generation/outputs/semantic_full/best.pt --output /home/tomaso-fontanini/projects/WeightFlow-Retrieval/Weights_Generation/outputs/semantic_full/evaluation`. Log: `Dataset_Creation_v2/outputs/stage_a_full/logs/stage_b_evaluate.log`.
- 2026-12-15T14:45:53.765561+00:00 — Completed stage_b_evaluate.

- 2026-12-15T14:45:53.771808+00:00 — Started stage_c_fixed_protocol. Command: `conda run -n weightflow python /home/tomaso-fontanini/projects/WeightFlow-Retrieval/Retrieval/evaluate_semantic_locked.py`. Log: `Dataset_Creation_v2/outputs/stage_a_full/logs/stage_c_fixed_protocol.log`.
- 2026-12-15T14:49:29.287062+00:00 — Completed stage_c_fixed_protocol.

## Completed full comparison

# COCO semantic teacher retrieval comparison

Three-seed exhaustive text-to-image retrieval on 25,010 test captions against 5,000 images. Alpha was selected on validation. The common unseen-text subset excludes normalized captions encountered by either generator.

| Method | R@1 | R@5 | R@10 | Mean recall | Mean rank | Median rank | MRR | Cached ms/query |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CLIP | 30.4278 | 55.9696 | 66.8733 | 51.0902 | 24.5356 | 4.0000 | 0.4255 | 0.0027 |
| original_B3 | 31.4754 | 57.3491 | 68.2727 | 52.3657 | 22.9480 | 4.0000 | 0.4376 | 0.0131 |
| original_B7 | 30.8410 | 56.6587 | 67.3624 | 51.6207 | 24.2937 | 4.0000 | 0.4309 | 0.0637 |
| original_B8 | 32.0152 | 57.7995 | 68.4580 | 52.7576 | 25.3657 | 4.0000 | 0.4419 | 0.2470 |
| semantic_B3 | 32.4470 | 58.6725 | 69.3403 | 53.4866 | 22.1051 | 3.0000 | 0.4480 | 0.0134 |
| semantic_B7 | 31.6727 | 57.9795 | 68.7818 | 52.8113 | 22.2949 | 4.0000 | 0.4410 | 0.0638 |
| semantic_B8 | 33.2160 | 59.8947 | 71.1156 | 54.7421 | 19.4302 | 3.0000 | 0.4583 | 0.2463 |

The original single-positive teacher corpus contains 566,747 captions. The new train-only semantic teacher corpus contains 414,113. The two Stage B fits apply their own training eligibility masks. This comparison cannot isolate semantic supervision from the corpus change.

B3 is the fixed mean-teacher MLP, B7 uses one generated MLP and B8 aggregates eight. Latencies are warm batch-throughput measurements.

The original flow trained on 372,651 eligible captions and 1,490,604 teachers. The audit found 0 overlapping test image IDs and 0 overlapping test caption IDs.

The semantic flow trained on 372,703 eligible captions and 1,490,812 teachers. The audit found 0 overlapping test image IDs and 0 overlapping test caption IDs.

Validation selected semantic residual strengths of 0.1 for B3, 0.01 for B7, 0.05 for B8. The original ensemble retains its earlier validation choice.

On the 23,878 common unseen-text captions, test mean recall was 52.58% for CLIP, 53.95% for original_B3, 53.14% for original_B7, 54.34% for original_B8, 55.10% for semantic_B3, 54.31% for semantic_B7, 56.21% for semantic_B8.

[Validation and test metrics, including latency](summary.csv) · [Paired image-level bootstrap intervals](paired_comparisons.csv) · [Locked semantic alphas](selection.json)

semantic_B3 minus original_B3 in mean recall: +1.121 percentage points (paired 95% CI +0.986 to +1.256).

semantic_B7 minus original_B7 in mean recall: +1.191 percentage points (paired 95% CI +1.074 to +1.311).

semantic_B8 minus original_B8 in mean recall: +1.985 percentage points (paired 95% CI +1.637 to +2.360).

semantic_B8 minus semantic_B3 in mean recall: +1.255 percentage points (paired 95% CI +0.891 to +1.617).

semantic_B8 minus CLIP in mean recall: +3.652 percentage points (paired 95% CI +3.232 to +4.072).

Verified train-only corpus: Dataset_Creation_v2/outputs/stage_a_train_only/verification.json. Flow checkpoint: Weights_Generation/outputs/semantic_full/best.pt. Per-seed results and paired intervals: Retrieval/outputs/semantic_full/comparison.
