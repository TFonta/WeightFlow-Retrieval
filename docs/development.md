# Development and validation

Use the existing `weightflow` Conda environment. No training artifacts need to be rebuilt for code navigation or the regression checks below. Tests read actual cached COCO data, teacher weights and flow checkpoints; missing artifacts are prerequisites to restore, not a reason to manufacture substitute results.

## Run the tests

The [Bash launchers](../scripts/README.md) handle working directories automatically:
run `./scripts/test.sh` from the repository root, or supply `stage-a`, `stage-b`
or `retrieval` for one suite. The equivalent Python commands follow.

From the repository root:

```bash
conda run --no-capture-output -n weightflow python -m pytest -q \
  Weights_Generation/tests Retrieval/tests
```

The original Stage A configuration contains paths relative to `Dataset_Creation/`. Run its suite from that folder:

```bash
cd Dataset_Creation
conda run --no-capture-output -n weightflow python -m pytest -q tests
```

Stage A checks sampling exclusions, independent Adam updates, exact parameter reconstruction, partitioning and shard serialization. Stage B checks normalization/PCA, conditioning, integration, optional permutation alignment and deterministic checkpoint resume. Stage C checks checkpoint inversion, chunked aggregation, common noise, CLIP equivalence at alpha zero, stable rankings, Torch/FAISS retrieval and split audits. `Retrieval/tests/test_comparison.py` also replays the original and semantic paired confidence intervals from saved COCO ranks.

The optimizer tests run a few updates on real examples and write only to pytest temporary directories. They do not retrain the saved experiments. Full v2 integrity verification is available through `Dataset_Creation_v2/scripts/verify.py`; it reads every shard and is substantially more expensive than these tests. Use the same `WEIGHTFLOW_V2_RUN` and `--config` as the corresponding build.

## Formatting and static checks

`pyproject.toml` defines Python 3.11 syntax, 100-column formatting and checks for unused imports, undefined names and basic syntax/style errors. Output artifacts are excluded.

With Ruff available in the active environment:

```bash
conda run -n weightflow ruff format Dataset_Creation Dataset_Creation_v2 Weights_Generation Retrieval
conda run -n weightflow ruff check Dataset_Creation Dataset_Creation_v2 Weights_Generation Retrieval
```

Ruff is optional developer tooling, not a training/runtime dependency. This cleanup used the already-installed Ruff executable through `conda run -n weightflow`; the pinned experiment environment was left unchanged.

## Compatibility rules

- Preserve the ordered `parameter_spec`, model state-dict keys, preprocessing buffers and tensor dtypes for existing checkpoints.
- Keep dataset/query IDs, partitions, normalization scope and negative/positive exclusions unchanged during refactors.
- Preserve the order of random draws and numerical reductions. Equivalent formulas can differ near ranking ties or in an almost-zero output-bias gradient.
- Keep independent teacher losses summed. Preserve sample-count normalization for Stage B gradient accumulation and its final partial batch.
- Keep run fingerprints, CLI flags and saved result columns compatible. Internal helpers can move; established imports from `run_ablations` and `compare_semantic_full` remain available for callers.
- Give changed experiments their own configuration and output directory. Original and semantic models require their matching Stage A manifests.

## What this cleanup changes

The refactor centralizes retrieval protocol identity and paired statistics, shares the semantic loss without importing a build script, removes one-use pipeline verification wrappers, simplifies stage dispatch and names the main training/scoring tensors explicitly. Comments explain the shape contracts and numerical constraints. Formatting is consistent across the four implementation folders.

Model architectures, checkpoint schemas, scientific settings and artifact paths stay unchanged. Stateful classes remain where they own a model, shard cache, image index or aggregation state. Numerical experiment reports remain as produced by their original runs.

Validation of this cleanup passed all 29 real-data tests (5 Stage A, 9 Stage B,
15 retrieval/statistics), Ruff checks and nine CLI help/import checks. A separate
CPU comparison against the saved pre-refactor source reproduced teacher weights
and diagnostics with both sampling modes and initialization perturbations,
semantic teachers with and without matched controls, Euler/RK4 generated weights,
and exhaustive/two-stage B1–B9 ranks and diversity. Both original and semantic
checkpoints retained identical cache signatures. These were bounded regression
checks on existing artifacts; the full experiments were not rerun.
