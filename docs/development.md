# Development and validation

Use the `weightflow` Conda environment with the package installed (`pip install -e .`). No training artifacts need to be rebuilt for code navigation or the checks below. Tests read actual cached COCO data, teacher weights and flow checkpoints; missing artifacts are prerequisites to restore, not a reason to manufacture substitute results.

## Run the tests

From the repository root:

```bash
make test                                                     # or
conda run --no-capture-output -n weightflow python -m pytest -q tests
```

All suites live in `tests/` and run from the root. The original Stage A config names its storage relative to the repository root, so `tests/test_teachers.py` changes into it while it runs; `--config` selects another Stage A config (default `configs/teachers/stage_a.yaml`).

| File | Checks |
|---|---|
| `test_teachers.py` | Sampling exclusions, independent Adam updates, exact parameter reconstruction, partitioning, shard serialization |
| `test_flow.py` | Normalization/PCA, conditioning, integration, optional permutation alignment, deterministic checkpoint resume |
| `test_retrieval.py` | Checkpoint inversion, chunked aggregation, common noise, CLIP equivalence at alpha zero, stable rankings, Torch/FAISS retrieval, split audits |
| `test_protocol.py` | Run signatures and selection provenance |
| `test_comparison.py` | Original and semantic paired confidence intervals replayed from saved COCO ranks |

The optimizer tests run a few updates on real examples and write only to pytest temporary directories. They do not retrain the saved experiments. Full semantic integrity verification is `weightflow teachers verify --config ...`; it reads every shard and is substantially more expensive than these tests.

## Golden outputs

`tests/golden/` guards the refactor. `record_new.py` runs the package on small real-data slices and saves teacher weights, diagnostics, flow training and generation, and retrieval ranks; `compare.py` requires them to match a recording of the `pre-refactor` tag at absolute tolerance 0:

```bash
python tests/golden/record_new.py --out tests/golden/new.pt
python tests/golden/compare.py tests/golden/old.pt tests/golden/new.pt   # every section must print ok
```

`old.pt` is git-ignored. It was recorded from the `pre-refactor` tag by the phase-0 recorder (`git show fb95390:tests/golden/record_old.py`, run inside a checkout of that tag, since it calls the old entry points). Re-record it only that way; the old folders' code no longer exists on this branch.

## Formatting and static checks

`pyproject.toml` defines Python 3.11 syntax, 100-column formatting and checks for unused imports, undefined names and basic syntax errors. Output artifacts are excluded. With Ruff available in the active environment:

```bash
ruff format weightflow tests
ruff check weightflow tests
```

Ruff is optional developer tooling, not a runtime dependency.

## Compatibility rules

- Preserve the ordered `parameter_spec`, model state-dict keys, preprocessing buffers and tensor dtypes for existing checkpoints.
- Keep dataset/query IDs, partitions, normalization scope and negative/positive exclusions unchanged during refactors.
- Preserve the order of random draws and numerical reductions. Equivalent formulas can differ near ranking ties or in an almost-zero output-bias gradient.
- Keep independent teacher losses summed. Preserve sample-count normalization for Stage B gradient accumulation and its final partial batch.
- Keep run fingerprints, CLI flags and saved result columns compatible. Run IDs and signatures include the config *contents*, so editing a shipped YAML file invalidates resume and acceptance of existing builds. Add new settings as optional keys that default to the old behavior, and give a changed experiment its own config and output directory.
- Original and semantic models require their matching Stage A manifests.

## Refactor history

The code moved from four stage folders into the `weightflow` package in phases without numeric changes; [refactor_plan.md](refactor_plan.md) records each phase, its verification and the behavior changes that were made deliberately. After the refactor the stage folders and their saved results were deleted; outputs now go under `outputs/`.
