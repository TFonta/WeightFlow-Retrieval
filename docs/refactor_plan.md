# Refactor plan

Goal: rewrite the codebase to be simpler and smaller, keep every current capability, keep
existing artifacts (features, teacher shards, manifests, flow checkpoints, saved selections)
loadable, and fix the bugs listed below.

Current size: ~7,100 lines of Python in 88 files, plus ~650 lines of Bash launchers.
Realistic target: ~4,000 lines in one installable package.

---

## 1. What the code does today (one paragraph per stage)

- **Stage A (`Dataset_Creation/`)**: caches frozen CLIP features for Karpathy train(+restval),
  then fits `M` small MLPs per caption (`score = q·z + alpha * mlp(z)`), batched with `vmap`,
  writes resumable shards and a manifest with normalization moments.
- **Stage A v2 (`Dataset_Creation_v2/`)**: same as Stage A, but with semantic multi-positive
  supervision (FAISS caption-neighbor mining, confidence-weighted CE), optional matched
  single-positive controls, its own analysis/verification, and a 300-line orchestrator.
  It imports Stage A modules via `sys.path` hacks.
- **Stage B (`Weights_Generation/`)**: `TeacherCorpus` streams eligible teachers; fits
  normalization (+ optional PCA, optional Git Re-Basin alignment); trains a conditional
  flow-matching velocity field (DeepWeightFlow MLP or FiLM residual MLP) with EMA and resume.
- **Stage C (`Retrieval/`)**: caches val/test features, audits leakage, generates K MLPs per
  query, scores the gallery (exhaustive or two-stage), aggregates (mean/max/LSE/uncertainty),
  runs B1–B9 baselines, validation sweeps, test evaluation, paired image-clustered bootstrap.

## 2. Main sources of complexity

1. **`sys.path` hacks and a name clash.** `Weights_Generation/common.py` and
   `Dataset_Creation_v2/src/utils/io.py` insert `Dataset_Creation/` into `sys.path`, so `src`
   means Stage A's package, while `Dataset_Creation_v2.src` also exists. Importing
   `Weights_Generation.common` has the side effect of making `src.*` importable for Stage C.
   Stage A tests must run from inside `Dataset_Creation/`.
2. **Two Stage A implementations.** v2 duplicates the teacher loop (`train_pair` vs
   `train_batch`), the shard builder (`shard`/`build` vs `make_shard`/`_build`), analysis
   (324 vs 232 lines) and has its own verification.
3. **CLIP loading duplicated 3×**: `Dataset_Creation/src/data/features.py`,
   `Weights_Generation/generate.py::encode_text`, `Retrieval/data.py::Encoder`.
   Feature extraction duplicated 2× (`features.extract`, `data.cache_split`).
4. **Five overlapping Stage C drivers**: `evaluate.py`, `run_ablations.py`,
   `evaluation/alpha_controls.py`, `evaluate_semantic_locked.py`, `compare_semantic_full.py`.
   All do "plans × seeds → run_group → ranks → bootstrap", each with its own caching.
   `compare_semantic_full.py` (375 lines) is documented as historical and is used by nothing.
5. **Two weight loaders**: `WeightDataset` (Stage A, used only by tests) and `TeacherCorpus`.
6. **Hard-coded experiment paths in code**: `evaluate_semantic_locked.py` and
   `Dataset_Creation_v2/src/pipeline.py` hard-code config/output paths; v2 build has a special
   case `if OUT.name == "stage_a_train_only"` for pilot reuse and 2-GPU spawn.
7. **Orchestration in two layers**: Python `pipeline.py` + 10 Bash launchers (+ their README).
8. Scattered `torch.set_num_threads(2|3|4)`, atomic-write helpers duplicated
   (`save_tensor`, `write_frame`, `save_json`).

## 3. Bugs and fragile spots found

Severity: **B** = real bug, **R** = reproducibility/robustness risk, **N** = minor.

| # | Sev | Where | Problem | Proposed fix |
|---|---|---|---|---|
| 1 | B | `Dataset_Creation_v2/src/pipeline.py::run_stage_c` | Appends the whole "Completed full comparison" report to `PROGRESS.md` **every time it runs**, even when the stage is skipped. More generally, the orchestrator writes run logs into a tracked doc. | Write run logs to `outputs/.../logs/` only; never modify docs from code. |
| 2 | R | `Dataset_Creation/src/training/build.py::_build` | `run_id` hashes the full config **including `training.cuda_devices`, `device` and `gpu` name**. Resuming a partial build with a different GPU count or on another machine raises "Incompatible run", although the results would be identical (teacher RNG is per caption/replica). | Exclude execution-only fields (devices, gpu, thread counts) from the run fingerprint. Keep them as informational metadata. **Existing run_ids must still be accepted** → only applies to new runs. |
| 3 | R | `Dataset_Creation_v2/src/training/build.py::build` | Multi-GPU is only used when `OUT.name == "stage_a_train_only"` and exactly 2 GPUs; pilot-shard reuse is also tied to that name. | Make multi-GPU a config option (shared with Stage A). Drop pilot reuse (one-off optimization; the run is complete). |
| 4 | R | `Dataset_Creation_v2/src/training/teacher_trainer.py::train_pair` | Any non-finite teacher raises and aborts the whole build; `teacher_valid_mask` is always all-true. Stage A instead masks invalid teachers. | One trainer, one policy: mask invalid teachers (Stage B already filters on the mask). |
| 5 | N | `Retrieval/evaluation/comparison.py::bootstrap_intervals` | Resamples `gallery_count` clusters including images with **zero** captions in the subset (affects the `unseen_text` subset). Slightly distorts CI width. | Resample only non-empty clusters. **Changes reported CIs slightly** → see decision D4. |
| 6 | N | `Retrieval/models/generated_retriever.py::Retriever.__init__` | Mutates the caller's config (`cfg["retrieval"]["alpha"] = ...` when `None`). Since `protocol.signature` hashes the config, this can change the signature depending on call order. | Resolve alpha into a local field; never mutate config. |
| 7 | N | `Retrieval/data.py::Encoder`, `Weights_Generation/generate.py::encode_text` | OpenAI CLIP cache dir hard-coded to `~/.cache/clip`, ignoring `clip.openai_cache_dir` from Stage A config. | One CLIP loader that reads the cache dir from the encoder metadata/config. |
| 8 | R | `Retrieval/evaluation/protocol.py::signature` | Fingerprint uses file **path + size + mtime**. Copying, moving or `touch`-ing a checkpoint invalidates every saved selection, while a different file with the same mtime/size would pass. | Keep the current function for existing caches (compatibility), add a content hash for new runs. |
| 9 | N | `Dataset_Creation/src/data/weights.py::normalization` | Uses `data` (last loop variable) after the loop for `reference_weights`. Works only because all shards share the reference. | Pass the reference explicitly. |
| 10 | N | `Dataset_Creation/src/training/build.py::assemble` | Re-reads every shard 2× (5× with `consolidate`). Slow on the 3–4k-shard runs. | Single pass collecting everything. |
| 11 | N | `Retrieval/evaluate.py::evaluate` | Builds `Retriever` twice (loads checkpoint twice). | Build once from the selected checkpoint. |
| 12 | N | `Retrieval/evaluation/experiment.py::write_frame/save_json` | Temp file is `path.with_suffix(".tmp")`, so `x.csv` and `x.json` in one folder share a temp name. | Use the shared atomic writer (`NamedTemporaryFile` in the same dir). |
| 13 | N | `Weights_Generation/data/weight_dataset.py` | Imports `src.utils.io.file_digest` which only resolves because `common.py` mutated `sys.path`. | Fixed by the package layout. |

Not bugs (checked): the derangement in Stage B `evaluate.py`, gradient-accumulation flush on
the final partial batch, the `ScoreAccumulator` parallel-variance merge, the two-stage
`positive_rank` tail handling, the held-out pseudo-positive exclusion from negative pools,
and positive/confidence alignment in `train_pair`.

The test suite reads real artifacts and was **not run** for this plan.

## 4. Target layout

One installable package (`pip install -e .`), no `sys.path` manipulation, tests runnable from
the repo root.

```
weightflow/
  io.py            # yaml, atomic save (tensor/json/csv), digest, device, thread setup
  coco.py          # Karpathy records (train/restval/val/test), one place
  clip.py          # ONE encoder loader + CocoImages dataset + feature extraction
  mlp.py           # RetrievalMLP, parameter_spec, flatten/unflatten,
                   # batched_forward (vmap) and mlp_scores (fused)
  teachers/        # Stage A, original + semantic in one implementation
    sampling.py    # candidate_pools, step_candidates, pack
    losses.py      # ranking_loss, weighted_loss
    mining.py      # semantic positives (FAISS)
    trainer.py     # ONE batched loop; supervision = single | semantic; optional control arm
    build.py       # ONE shard builder (resume, multi-GPU, manifest assembly)
    analysis.py    # merged diagnostics (single + semantic sections)
    verify.py
  flow/            # Stage B
    corpus.py      # TeacherCorpus (WeightDataset removed)
    preprocessing.py  # normalization + PCA + alignment
    models.py      # Conditioning, ConditionalMLP, ResidualMLP, WeightFlow (same state-dict keys)
    matching.py    # objective + solvers
    train.py  evaluate.py  generate.py
  retrieval/       # Stage C
    features.py    # val/test cache + audit
    retriever.py   # Retriever, initial_noise
    scoring.py     # score_gallery, ScoreAccumulator, GalleryIndex, streaming_topk
    metrics.py     # ranks, metrics, paired bootstrap
    experiment.py  # run_group, benchmark, plans, signature
    select.py      # validation sweeps (run_ablations + alpha_controls)
    evaluate.py    # test evaluation; a "comparison" mode replaces evaluate_semantic_locked
  cli.py           # one entry point: `weightflow <stage> <command> --config ...`
configs/           # all YAML, grouped by stage
tests/
```

Artifacts stay where they are (`Dataset_Creation*/outputs`, `Weights_Generation/outputs`,
`Retrieval/outputs`); configs point to them. Moving 150+ GB of outputs is a separate, optional
step after the rewrite (and would invalidate mtime-based signatures, see bug 8).

## 5. Compatibility constraints (must hold)

- Existing artifacts are saved as plain tensors/dicts with `weights_only=True`, so module moves
  are safe. **Keep**: `parameter_spec` order, `WeightFlow` buffer names, the field state-dict keys
  (`condition.*`, `net.*`, `input`, `blocks.*`, `output.*`), manifest/shard keys.
- Keep RNG streams identical: `teacher_rng(seed, caption_id, replica, 71)`, pool RNG
  `[seed, qid, 11]`, partition `[seed, 12]`, probes `[seed, 13]`, mining `[seed, qid, 923]`,
  `initial_noise` formula, shuffle seed `+50001`, bootstrap seeds `1329` / `20261215`.
- Keep `protocol.signature` semantics **and the retrieval config schema** for existing outputs,
  otherwise saved `selection.json` files stop matching and test evaluation refuses to run.
- Keep loss sums (not means) and Stage B sample-count gradient normalization.

## 6. Decisions needed from you

- **D1. Historical scripts.** Delete `Retrieval/compare_semantic_full.py` (unused, historical)?
  Fold `evaluate_semantic_locked.py` into a config-driven "comparison" mode? *Recommended: yes to both.*
- **D2. v2 pilot-shard reuse** in the train-only build. Remove? *Recommended: yes* (run complete).
- **D3. Bash launchers.** Replace the 10 scripts + 209-line README with one Python CLI and a
  short `Makefile`/one wrapper script? *Recommended: yes.*
- **D4. Bootstrap fix (bug 5).** It slightly changes `unseen_text` CIs in saved reports.
  Apply only to new runs (keep old reports as-is)? *Recommended: yes, apply to new runs only.*
- **D5. Matched-control arm** (pilot only). Keep it as an option in the unified trainer?
  *Recommended: keep* (needed to reproduce the pilot comparison).

## 7. Phases

Each phase ends with tests green and a commit. Run `/clear` between phases; start each new
session with "Read docs/refactor_plan.md and do phase N".

| Phase | Work | Suggested model |
|---|---|---|
| 0 | Commit current work; tag `pre-refactor`. Write a **golden-output script** that, on CPU and in a few minutes, records: Stage A teachers for ~8 queries (both supervisions, with/without control), normalization from 2 shards, Stage B generated weights (Euler + RK4, fixed seed), Stage C ranks for B1–B9 on ~256 val queries (exhaustive + two-stage), and the bootstrap output on saved ranks. Save to `tests/golden/`. | Sonnet |
| 1 | Package skeleton + `pyproject` install; `io.py`, `coco.py`, `clip.py`, `mlp.py`. Old folders keep working by importing from the new package (thin shims). | Sonnet |
| 2 | `teachers/`: unify Stage A + v2 (trainer, builder, analysis, verify, mining). Fix bugs 2, 3, 4, 9, 10. Golden check: identical teacher weights. | Opus to design the unified trainer/builder interface, Sonnet to write it |
| 3 | `flow/`: move Stage B, drop `WeightDataset`, keep checkpoint format. Golden check: identical generated weights; load existing `best.pt`. | Sonnet |
| 4 | `retrieval/`: merge the five drivers into `experiment` + `select` + `evaluate`. Fix bugs 5 (new runs), 6, 7, 8, 11, 12. Golden check: identical ranks; existing `selection.json` still accepted. | Sonnet; Opus for the driver merge if it gets tangled |
| 5 | One CLI, configs moved to `configs/`, docs rewritten (README, code guide). Remove Bash launchers per D3. | Sonnet (Haiku for doc touch-ups) |
| 6 | Delete old folders' code (keep their `outputs/`). Full test run + `/code-review` on the diff. | Sonnet |

### Phase 0 status: done (2026-12-18)

- Branch `refactor`, tag `pre-refactor` (snapshot of all work before the rewrite). D1–D5: recommended options accepted.
- `tests/golden/record_old.py` records 6 sections on CPU in ~70 s: `stage_a_original`
  (2 variants incl. explicit extra positives, noise, fixed pool, capped positives; pools;
  partition; 2-shard normalization), `stage_a_semantic` (with/without control arm; mining on 16
  queries), `stage_a_analysis`, `stage_b` (3 tiny 2-epoch trainings: residual/per-layer,
  DeepWeightFlow+PCA/global, aligned absolute/per-parameter; each followed by `evaluate`),
  `generation` (3 real checkpoints, Euler + RK4 + trajectory), `stage_c` (B1–B9 exhaustive and
  two-stage on 256 val queries with diversity, `retrieve` in 3 modes, FAISS/torch search,
  shuffle, paired bootstrap on saved semantic test ranks).
- Output `tests/golden/old.pt` (git-ignored; regenerate from tag `pre-refactor`).
  Compare with `python tests/golden/compare.py tests/golden/old.pt tests/golden/new.pt`.
- Two consecutive recordings are bitwise identical. Stage C needs `torch.set_num_threads(1)`:
  multithreaded CPU matmuls vary by ~1e-8 between runs, enough to flip a near-tie rank.
  Keep the new-code recorder single-threaded for Stage C too.
- For later phases: write `tests/golden/record_new.py` with the same section names and keys,
  calling the new package, then compare. Exact equality is the target; any tolerance must
  be justified in the commit message.

### Phase 1 status: done (2026-12-18)

- `pyproject.toml` now has a `[project]` section (setuptools, package `weightflow` only; ruff
  config kept). Installed with `pip install -e .` in the `weightflow` env.
- New modules, code moved verbatim (no math changes):
  - `weightflow/io.py`: `read_config`, `path_of`, `device_for`, `digest`, `file_digest`,
    `save_tensor`/`load_tensor`, plus atomic `save_json` / `write_csv` (unique
    `NamedTemporaryFile` in the target dir; bug 12 fixed for the Stage C drivers, which now use them).
  - `weightflow/coco.py`: `training_records` (train/restval) and `split_records` (val/test).
  - `weightflow/clip.py`: `load_clip` (one loader, cache dir is an argument), `Clip`
    (normalized encoder), `CocoImages`, `encode_batches`.
  - `weightflow/mlp.py`: `RetrievalMLP`, `parameter_spec`, `flatten`, `unflatten`,
    `batched_forward`, `mlp_scores`, `retrieval_model`.
- Old modules are shims or thin callers: `src/utils/io.py`, `src/models/{parameter_spec,retrieval_mlp}.py`,
  `src/data/features.py` (`extract` uses `load_clip`/`encode_batches`), `Retrieval/data.py`
  (`Encoder` subclasses `Clip`; `cache_split` uses `split_records`), `Retrieval/utils/scoring.py`
  (re-exports `mlp_scores`), `Weights_Generation/common.py`, `Weights_Generation/generate.py::encode_text`,
  `Retrieval/evaluation/experiment.py` (`save_json`, `write_frame` come from `weightflow.io`).
- Bug 13 is fixed (`weight_dataset.py` imports `file_digest` from `weightflow.io`). Bug 7 is fixed
  in the loader; the Retrieval/generate callers still pass no cache dir, so they keep
  `~/.cache/clip` (same as before). Wiring the config value through is phase 4.
- `sys.path` hacks remain where old `src.*` imports need them (marked `TODO phase 2`):
  `Weights_Generation/common.py` (`src.data.weights`), `Dataset_Creation_v2/src/utils/io.py`,
  `Dataset_Creation/scripts/*.py`, `Dataset_Creation/tests/conftest.py`. The `Weights_Generation`/`Retrieval`
  scripts still insert the repo root because those folders are not part of the installed package yet.
- Verification: golden `old.pt` vs `new.pt` all 6 sections `ok` at atol 0; `pytest Weights_Generation/tests
  Retrieval/tests` 24 passed; `pytest Dataset_Creation/tests` 5 passed; `--help` ok on all 15 CLIs.
  The new `Clip` encoder matches the old inline loading bit-for-bit on the real Stage A encoder
  (ViT-B-32/openai).
- Not exercised by any test: the cold paths of `extract_features` and `cache_split` (image
  extraction from disk); they were refactored mechanically and are untested end to end.

### Phase 2 status: done (2026-12-18)

- New `weightflow/teachers/`: `sampling.py`, `losses.py`, `trainer.py`, `mining.py`, `build.py`,
  `analysis.py`, `verify.py`. Stage A feature extraction moved to `weightflow.clip.extract_features`.
- **One trainer**, `train_teachers(..., confidence=None | per-teacher weights, control=False,
  probe_indices=None)`: single-positive ranking loss or semantic weighted CE, optional matched
  control arm (same init and negative draws), oracle diagnostics for arm 0 when probes are given.
  It returns a `TeacherBatch` (weights/valid/curves as `[arms, B, ...]`). It replaces `train_batch` and `train_pair`.
- **One builder**: `single_shard` / `semantic_shard` build pools and annotations, and `fit_queries`
  batches teachers the same way for both. One scheduler handles resume checks and the
  `training.cuda_devices` round-robin (bug 3; the `stage_a_train_only` special case and pilot-shard
  reuse are gone, D2), and `assemble` writes manifest (+ `weights.pt`) in one pass (bug 10).
  `normalization(shards, reference)` takes the reference explicitly (bug 9); Stage B passes it.
  Semantic builds now mask invalid teachers instead of raising (bug 4), and also store
  `baseline_valid_mask` (with controls) and `batch_resources`.
- **Run fingerprints (bug 2)**: new run ids ignore `training.{device,cuda_devices,num_threads}`
  and the `device`/`gpu` metadata. `choose_run_id` adopts the id stored in an existing build
  (first shard, else `neighbors.pt`) if it equals the new or the legacy formula, so existing
  builds resume and `analyze_semantic` / `verify_semantic` accept existing outputs (checked on
  `stage_a_full` and `stage_a_train_only`).
- Old modules are shims with their old signatures (`make_shard`, `shard`, `train_batch`,
  `train_pair`, `mine(cfg, f, h, sig)`, `analyze`, `verify`), so `record_old.py` and the old tests
  still run. The v2 `config()`/`OUT` handling (`WEIGHTFLOW_V2_RUN`) stays in
  `Dataset_Creation_v2/src/utils/io.py` until the CLI phase. `Weights_Generation/common.py` and the
  Stage A scripts no longer touch `sys.path`. `WeightDataset` stays in `src/data/weights.py`
  until phase 3 (only the old Stage A tests use it, so their `conftest.py` keeps a `TODO phase 3` sys.path line).
  `weightflow.io.REPO_ROOT` resolves repo-relative config paths until configs move (phase 5).
- Golden: `tests/golden/record_new.py` (new API for the Stage A sections, `record_old.py`
  functions for B/C) and `record_old.py` through the shims both match `old.pt`, all 6 sections at
  atol 0. `record_old.py` now inserts `Dataset_Creation/` into `sys.path` itself.
- End-to-end checks outside the golden file (tiny CPU builds, old code from a `pre-refactor` worktree vs new):
  - Single (40 queries, 3 shards, consolidate) and semantic (40 queries, controls) builds:
    identical shards, manifest and `weights.pt`. Only `run_id` (new formula), the output path
    and the new `baseline_valid_mask` differ.
  - The new code resumes the old-code builds (legacy ids) and rebuilds byte-identical manifests.
    Device changes resume; seed/steps/mining changes are rejected.
  - 2-GPU builds equal 1-GPU builds.
  - Semantic `verification.json`, `analysis.json` and the analysis CSVs are identical to the
    old code's (apart from `run_id`).
- Surprise: batch layout does not change results. Stage A split teachers into fixed chunks and
  v2 used `np.array_split`, yet on CPU the weights are bitwise equal either way (1 and 4 threads),
  so both now use fixed chunks. Pool similarities are computed in `teacher_batch_size` query chunks
  for both. That equals what every past run did (shard width == batch size), but a past v2 run
  whose shard was larger than its batch size would rank near-ties differently on replay.
- Not smaller yet: `weightflow/teachers/` is ~1,930 lines vs ~1,870 for the old Stage A + v2
  modules. The duplicated loop and builder are gone, but the two analyses and the verifier
  moved nearly verbatim, and docstrings plus legacy-id support were added. The two analyses measure
  different things (oracle ranks/probe diversity vs. held-out pseudo-positive retrieval); merging
  them further is optional.

### Phase 3 status: done (2026-12-18)

- New `weightflow/flow/`: `corpus.py` (`TeacherCorpus`), `preprocessing.py` (Git Re-Basin
  `align`, normalization `fit`/`normalize`/`inverse`, `fit_pca`), `models.py` (`Conditioning`,
  `ConditionalMLP`, `FilmBlock`, `ResidualMLP`, `WeightFlow`, `load_generator`), `matching.py`
  (`source`, `loss`, `integrate`), `train.py`, `evaluate.py`, `generate.py`, plus `plots.py`
  (the evaluation figures, moved as-is; not in the target layout). Code moved without changes to
  the math; `train`, `evaluate` and `generate` now expose a `main()` for the CLI.
- Every old `Weights_Generation/*` module is a re-export shim; the three scripts
  (`train.py`, `evaluate.py`, `generate.py`) just call `main()` and no longer touch `sys.path`.
  `weightflow.io.resolve` replaces `Weights_Generation.common.resolve` (same repo-root semantics).
- `WeightDataset` is deleted (Stage A `src/data/weights.py` keeps only the `normalization`
  shim). The two Stage A tests that used it now check the training count from the manifest
  mask; the lazy-vs-consolidated item comparison is dropped (the tests already assert
  shard == consolidated tensors).
- Tests ported to the new API (no `sys.path`, no `src.*`): `Dataset_Creation/tests/*` use
  `weightflow.teachers`; `Weights_Generation/tests` use `weightflow.flow` (the resume test patches
  `weightflow.flow.train.TeacherCorpus/save_tensor`). Their location moves in phase 5.
- `weightflow/teachers/verify.py` imports `TeacherCorpus` directly (no `sys.path` hack).
- Golden: `record_new.py` now uses `weightflow.flow` for the `stage_b` and `generation` sections
  (generation loads three real `best.pt` files); only `stage_c` still goes through `Retrieval`.
  It and `record_old.py` (through the shims) match `old.pt` in all 6 sections at atol 0.
  All six existing `best.pt` checkpoints load with the new `load_generator`.
- Verification: `pytest Weights_Generation/tests Retrieval/tests` 24 passed; `pytest
  Dataset_Creation/tests` (from `Dataset_Creation/`) 5 passed; `--help` ok on all 15 CLIs.
- `generate.py --query ...` (real CLIP + `residual_flow/best.pt`, CPU) writes weights identical to the
  `pre-refactor` script's. Not exercised: `TeacherCorpus` on the full semantic manifests (same code,
  only its imports changed).

### Phase 4 status: done (2026-12-18)

- New `weightflow/retrieval/`: `scoring.py` (`ScoreAccumulator`, `cosine`, `score_gallery`,
  `streaming_topk`, `GalleryIndex`), `metrics.py` (`positive_rank`, `metrics`, `diversity`,
  bootstrap statistics), `features.py` (val/test cache, audit, `prepare`), `retriever.py`,
  `experiment.py` (`run_group`, `benchmark`, plans, fingerprints), `select.py` (validation
  sweeps + independent-alpha controls), `evaluate.py` (test evaluation + comparison mode),
  `retrieve.py` (query CLI) and `plots.py` (figures; not in the target layout).
- **Drivers merged (D1)**: `run_ablations` and `alpha_controls` are `select`/`alpha_controls`
  in `select.py`; `evaluate` and `evaluate_semantic_locked` are `evaluate`/`compare` in
  `evaluate.py` (`evaluate.py --config semantic.yaml --compare-with baseline.yaml`).
  `compare` takes both configs as arguments (no hard-coded paths) and derives the report's
  counts (captions, images, corpus sizes, seed count) from the data instead of embedding
  them; the locked-ensemble assertion now compares against the semantic config.
  `compare_semantic_full.py` is deleted. The old drivers remain as thin scripts, and
  `Retrieval/evaluate_semantic_locked.py` still runs the semantic comparison with no arguments.
- **Bugs**: 5 (opt-in, D4): `evaluation.bootstrap: nonempty` resamples only image clusters
  that have queries; the key is absent in existing configs (legacy behavior, and their
  fingerprints stay unchanged), and the mode is recorded in `protocol.json` /
  `comparison.json`. 6: `Retriever` no longer writes `alpha` into the config; it exposes
  `Retriever.alpha`, `defaults(cfg, alpha)` takes it explicitly, and `signature` resolves a null
  alpha itself, so it no longer depends on call order (the stored fingerprints were computed after the
  mutation, and still match). 7: `Encoder` and `generate.encode_text` use the Stage A config's
  `clip.openai_cache_dir` (`weightflow.clip.clip_cache_dir`). 8: `content_signature` hashes the
  config and the SHA-256 of each artifact; new runs write it (`current_signature`), and
  `signature_ok` accepts either kind, so existing `selection.json`, sweep CSVs and
  `comparison.json` keep validating (checked on the real files). 11: `evaluate` loads
  Stage A once and builds one `Retriever` from the selected checkpoint. 12: the drivers use the
  atomic `save_json`/`write_csv` from phase 1.
- Old `Retrieval/*` modules are re-export shims (old signatures kept, incl. `write_frame`),
  so `record_old.py` still runs; its stage C section now passes the resolved alpha
  (`getattr(rt, "alpha", None)`) to `defaults`. The scripts need no `sys.path` hack any more
  and `Dataset_Creation_v2/src/pipeline.py` uses `signature_ok`. Retrieval tests use the new API;
  new `Retrieval/tests/test_protocol.py` covers fingerprints, the no-mutation fix, the
  bootstrap option and the atomic writers.
- Golden: `record_new.py` now covers all six sections with the new package; it and
  `record_old.py` (via shims) match `old.pt` at atol 0. `pytest Weights_Generation/tests
  Retrieval/tests` 30 passed; `pytest Dataset_Creation/tests` 5 passed; `--help` ok on all CLIs.
- **Driver-level check on the GPU** (new `prepare` -> `select` -> `evaluate` val/test ->
  `compare`, written to scratch directories, compared with the existing outputs):
  - Every sweep CSV, the comparison tables, all comparison rank arrays and the report text are
    identical (apart from timing and a new `incremental_peak_mib` column in old sweeps).
  - `select` picked pool 500 instead of the stored 1000: the quality columns are identical and the
    tie-break is by measured latency (0.221 vs 0.224 ms), so it varies between runs. Not a regression, but
    a reason to keep `selection.json` files rather than regenerating them.
  - Re-running val and test with the *existing* selection locked: all 57 rank arrays per split,
    `per_seed.csv`, `paired.csv`, `summary.csv` and `protocol.json` match exactly.
- Docs not updated: `README.md`, `Retrieval/README.md`, `docs/code-guide.md` and `docs/development.md`
  still describe `compare_semantic_full.py` and the old module layout. They are rewritten in phase 5.

### Phase 5 status: done (2026-12-18)

- **Configs** moved with `git mv`, contents byte-identical (run fingerprints include config
  contents): `configs/teachers/` (`stage_a`, `stage_a_full`, `multi_positive`,
  `multi_positive_full`, `multi_positive_train_only`), `configs/flow/` (four flows) and
  `configs/retrieval/` (`retrieval`, `semantic_full`); `environment.yml` moved to the root.
  Stored signatures still validate (`signature_ok` on `selection.json` and the semantic
  `comparison.json`).
- **One CLI**: `weightflow GROUP COMMAND` (console script and `python -m weightflow`;
  `weightflow/cli.py` is a dispatch table, each command is a module's `main(argv)`):
  `teachers extract|build|analyze|build-semantic|mine|verify|analyze-semantic`,
  `flow train|evaluate|generate`,
  `retrieval prepare|select|evaluate|controls|plots|retrieve|validate`, `pipeline original|semantic`.
  `retrieval evaluate --compare-with BASELINE_CONFIG` is the old semantic comparison.
- **What the launchers' temp-config tricks became**: `--set section.key=value` on every
  config-driven command (`io.add_config_args`, `config_from_args`, `apply_overrides`);
  `flow train --resume auto` (use `<training.output>/latest.pt` if present; an existing output
  directory without resume still raises); a `--checkpoint` directory means `best.pt`
  (`flow evaluate|generate|retrieval validate`); `retrieval validate --checkpoint RUN` does the
  prepare, select and validation evaluation of `validate_retrieval_run.sh` (the Stage A manifest
  comes from the checkpoint); semantic commands take `--output` (default per shipped config:
  `Dataset_Creation_v2/outputs`, `.../stage_a_full`, `.../stage_a_train_only`) and `--steps`,
  replacing `WEIGHTFLOW_V2_RUN`. Original Stage A commands change into `Dataset_Creation/`
  (`--workdir`) after reading the config, so the YAML files stay unchanged.
- **Pipeline** ported to `weightflow/pipeline.py` (steps run as `python -m weightflow ...`
  subprocesses, logs in `Dataset_Creation_v2/outputs/stage_a_full/logs/`, same lock wait and
  skip checks). Bug 1 fixed: it no longer appends to the tracked `Dataset_Creation_v2/PROGRESS.md`.
  `pipeline original` is the old `pipeline.sh original`. On the completed workspace
  `pipeline semantic` runs end to end and skips every stage.
- **Launchers removed** (D3): `scripts/*.sh` and `scripts/README.md`; replaced by the CLI and a
  short `Makefile` (`test`, `original`, `semantic`, `semantic-pilot`).
- **Tests** moved to the root `tests/` (`test_teachers`, `test_flow`, `test_retrieval`,
  `test_protocol`, `test_comparison`) plus `test_cli` (command table resolves, overrides,
  checkpoint paths). `test_teachers.py` changes into `Dataset_Creation/` itself; `--config`
  defaults to `configs/teachers/stage_a.yaml`.
- **Docs** rewritten: `README.md`, `docs/code-guide.md`, `docs/development.md`; commands in the
  four stage READMEs now use the CLI (results and tables untouched).
- **Old folders**: their scripts remain thin wrappers (Phase 6 deletes them). The old
  `Dataset_Creation/scripts/*` now call `weightflow.teachers.cli`, so they need the new default
  config path. `tests/golden/record_old.py` was only repointed to the new config paths; it still
  runs through the shims, but a recording of the pre-refactor behavior must come from the
  `pre-refactor` tag (`old.pt` is that recording).
- **Verification**: golden `record_new.py` vs `old.pt`, all six sections ok at atol 0;
  `pytest tests` 60 passed; `--help` on all 19 commands and every remaining old script. Real
  runs through the CLI: `flow generate` with a run directory equals the `best.pt` path;
  `flow train --set ... --resume auto` (pilot manifest, scratch output; a changed `epochs`
  correctly refuses to resume); `flow evaluate DIR`; `teachers build` with `--set` overrides
  (checks the `Dataset_Creation/` chdir); `teachers analyze`; `teachers verify --steps 25` on the
  semantic 25-step pilot reproduces the stored `run_id`, status and checks;
  `retrieval retrieve` with `semantic_full.yaml`; `retrieval validate` for `pca_flow` into a
  scratch directory.
- **Not run**: `pipeline original` (it would retrain), `teachers extract`, `teachers mine`,
  `teachers build-semantic` and `retrieval prepare` on fresh data.

### Phase 6 status: done (2026-12-18)

- **Old code deleted** from `Dataset_Creation/`, `Dataset_Creation_v2/`, `Weights_Generation/`
  and `Retrieval/` (all shims, scripts, `src/` trees, `__init__.py` files). Each folder now holds
  only its README, `.gitignore` and `outputs/` (plus `PROGRESS.md` in v2 and
  `LICENSE-DeepWeightFlow` in `Weights_Generation/`, which `flow/models.py` cites). No tracked
  or untracked file under any `outputs/` was touched.
- `tests/golden/record_old.py` removed: it called the old entry points and cannot run on this
  branch. `old.pt` was recorded from the `pre-refactor` tag with it (`git show
  fb95390:tests/golden/record_old.py`). `record_new.py` no longer imports it; the few helpers it
  borrowed (`clean`, `flow_config`, paths) were inlined.
- Docs: removed the "compatibility wrapper" remarks; the Stage B README example now imports from
  `weightflow`.
- **`/code-review` (medium, target `pre-refactor`)** returned eight findings, but all of them
  describe the deleted code (the diff was read against the old tree). Checked against the new
  code:
  - Fixed: verification used bare `assert`s and would write `passed` under `python -O` →
    `verify_semantic` now refuses to run without assertions, and the mining caption check raises
    `ValueError`.
  - Fixed: the semantic comparison took the original B3/B7 plans by position → it now checks
    that the stored plans start with B3 and B7 (stored file does).
  - Already handled: bootstrap over empty clusters (opt-in `evaluation.bootstrap: nonempty`, D4),
    the `sys.path`/`src` collision and the hard-wired `stage_a_train_only` run name (both gone).
  - Left as is, behaviour preserved: `pipeline semantic` still raises when an existing
    `latest.pt` has other provenance than the verified train-only corpus (clear message; remove
    the Stage B output to retrain); teacher candidate width is computed from the configured
    negative counts (pools always supply them in the shipped configs); individual versus pooled
    two-stage tails differ only for `top_k` above the pool size, as documented.
- **Verification**: golden `record_new.py` vs `old.pt`, six sections ok at atol 0; `pytest tests`
  60 passed; `--help` on all 19 commands; `pipeline semantic` on the completed workspace skips
  every stage; `retrieval retrieve` with `semantic_full.yaml` returns results.

Exit criteria: all golden checks bit-identical (or within documented float tolerance), real-data
tests pass, `ruff check` clean, existing checkpoints and selections load without re-running
any experiment.
