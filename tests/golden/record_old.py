"""Record reference outputs of the pre-refactor code on small real inputs (CPU).

Usage, from the repository root:
    conda run -n weightflow python tests/golden/record_old.py --out tests/golden/old.pt
    conda run -n weightflow python tests/golden/compare.py tests/golden/old.pt other.pt

Each section calls the original public functions with reduced sizes (fewer queries,
optimizer steps and epochs) and stores tensors, never timings. Sections write
temporary files only under --scratch. The refactored package must reproduce these
values; see docs/refactor_plan.md, phase 0.
"""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.pop("WEIGHTFLOW_V2_RUN", None)

# Make the old `src` package importable (at tag pre-refactor, importing
# Weights_Generation.common did this as a side effect).
sys.path.insert(0, str(ROOT / "Dataset_Creation"))
import Weights_Generation.common  # noqa: E402,F401

FEATURES = ROOT / "Dataset_Creation/outputs/stage_a/features.pt"
SMALL_MANIFEST = ROOT / "Dataset_Creation/outputs/stage_a/manifest.pt"
TRAIN_ONLY = ROOT / "Dataset_Creation_v2/outputs/stage_a_train_only"
TIMING_KEYS = {
    "optimization_seconds",
    "peak_cuda_bytes",
    "seconds",
    "batch_resources",
    "latency_ms",
}


def clean(value):
    """Convert to types loadable with torch.load(weights_only=True); drop timings."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items() if k not in TIMING_KEYS}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported golden value {type(value)}")


# ---------------------------------------------------------------- Stage A (original)


def stage_a_original(scratch):
    from src.data.sampling import candidate_pools
    from src.data.weights import normalization
    from src.models.parameter_spec import flatten, parameter_spec
    from src.models.retrieval_mlp import RetrievalMLP
    from src.training.build import make_shard, partition
    from src.utils.io import load_tensor, read_config

    base = read_config(ROOT / "Dataset_Creation/configs/stage_a.yaml")
    base["teacher"]["optimization_steps"] = 8
    base["training"].update(device="cpu", teacher_batch_size=8)
    features = load_tensor(FEATURES)
    images = features["image_embeddings"]
    selected = torch.tensor([0, 5, 1000, 77777])
    validation = torch.tensor([False, True, False, False])
    # Two extra explicit positives for one caption exercise multi-positive ranking.
    extra = features["image_ids"][[10, 20]].tolist()
    relevance = {str(int(features["caption_ids"][5])): extra}
    probe = np.random.default_rng([42, 13]).choice(len(images), 256, replace=False)
    variants = {
        "default": {},
        "noise_fixed_pool": dict(
            teacher=dict(initialization_noise_std=0.01),
            sampling=dict(resample_each_epoch=False, max_positives_per_step=2),
        ),
    }
    result = {}
    for name, change in variants.items():
        cfg = deepcopy(base)
        for section, values in change.items():
            cfg[section].update(values)
        torch.manual_seed(cfg["training"]["seed"])
        model = RetrievalMLP(images.shape[-1], cfg["teacher"]["hidden_dims"])
        spec = parameter_spec(model)
        ref = flatten(dict(model.named_parameters()), spec).detach()
        context = dict(
            metadata=dict(run_id="golden"),
            reference_weights=ref,
            parameter_spec=spec,
            probe_image_ids=features["image_ids"][probe],
        )
        shard = make_shard(
            cfg,
            context,
            selected,
            validation,
            relevance,
            features,
            images,
            model,
            torch.tensor(probe),
        )
        result[name] = {
            k: shard[k]
            for k in (
                "weights",
                "weight_residuals",
                "teacher_valid_mask",
                "evaluation_negative_ids",
                "positive_image_ids",
                "associated_image_ids",
                "diagnostics",
                "reference_weights",
                "parameter_spec",
            )
        }
    # Pool construction on its own, including hard/random pools.
    sims = (features["query_embeddings"][77777] @ images.T).numpy()
    pools = candidate_pools(
        sims, np.array([3, 9]), base["sampling"], 256, np.random.default_rng([42, 1, 11])
    )
    result["pools"] = dict(
        positives=pools.positives, evaluation=pools.evaluation, hard=pools.hard, random=pools.random
    )
    result["partition"] = partition(
        np.array([1, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 9]), 0.25, np.random.default_rng([42, 12])
    )
    manifest = load_tensor(SMALL_MANIFEST)
    shards = [load_tensor(SMALL_MANIFEST.parent / e["path"]) for e in manifest["shards"][:2]]
    result["normalization_two_shards"] = normalization(shards)
    return result


def stage_a_analysis(scratch):
    from src.evaluation.analysis import analyze

    summary = analyze(SMALL_MANIFEST, scratch / "stage_a_analysis")
    return dict(summary=summary)


# ---------------------------------------------------------------- Stage A (semantic v2)


def stage_a_semantic(scratch):
    from Dataset_Creation_v2.src.data import semantic_positives
    from Dataset_Creation_v2.src.training.build import shard
    from src.models.retrieval_mlp import RetrievalMLP
    from src.utils.io import load_tensor, read_config

    cfg = read_config(ROOT / "Dataset_Creation_v2/configs/multi_positive_train_only.yaml")
    features = load_tensor(FEATURES)
    manifest = load_tensor(TRAIN_ONLY / "manifest.pt")
    mined = load_tensor(TRAIN_ONLY / "neighbors.pt")
    training = deepcopy(manifest["metadata"]["config"])
    training["teacher"]["optimization_steps"] = 8
    training["training"].update(device="cpu", teacher_batch_size=8)
    gallery = mined["gallery"]
    z = features["image_embeddings"][gallery]
    local = torch.full((len(features["image_ids"]),), -1)
    local[gallery] = torch.arange(len(gallery))
    context = dict(
        metadata=dict(config=training),
        reference_weights=manifest["reference_weights"],
        parameter_spec=manifest["parameter_spec"],
    )
    result = {}
    for controls in (False, True):
        c = deepcopy(cfg)
        c["teacher"]["train_matched_controls"] = controls
        torch.manual_seed(0)
        model = RetrievalMLP(z.shape[1], training["teacher"]["hidden_dims"])
        data = shard(c, context, mined, features, gallery, local, 0, 3, model, z)
        keys = [
            "weights",
            "initial_final_losses",
            "evaluation_negative_ids",
            "positive_image_ids",
            "semantic_positive_ids",
            "semantic_confidences",
            "training_confidences",
            "heldout_positive_ids",
            "associated_image_ids",
        ]
        if controls:
            keys.append("baseline_weights")
        result[f"controls_{controls}"] = {k: data[k] for k in keys}

    # Mining on a small query sample. Redirect its report so nothing is written to outputs/.
    semantic_positives.OUT = scratch / "mining"
    small = deepcopy(cfg)
    small["dataset"]["max_queries"] = 16
    small["semantic_mining"]["cache_neighbors"] = False
    mined_small = semantic_positives.mine(small, features, manifest, "golden")
    result["mining"] = {k: v for k, v in mined_small.items() if k != "gallery"}
    result["mining"]["gallery_size"] = len(mined_small["gallery"])
    return result


# ---------------------------------------------------------------- Stage B


def flow_config(scratch, name, **changes):
    from Weights_Generation.common import read_config

    cfg = read_config(ROOT / "Weights_Generation/configs/residual_flow.yaml")
    cfg["data"]["weights_path"] = str(SMALL_MANIFEST)
    cfg["model"].update(hidden_dim=64, residual_blocks=1, time_embedding_dim=16)
    cfg["model"]["text_condition_dim"] = 32
    cfg["training"].update(
        epochs=2,
        batch_size=256,
        gradient_accumulation=2,
        device="cpu",
        mixed_precision="fp32",
        output=str(scratch / name),
    )
    cfg["generation"].update(integration_steps=4, query_batch_size=16)
    cfg["evaluation"].update(num_queries=16, neighbor_train_teachers=512, probes=16)
    cfg["alignment"]["cache"] = str(scratch / "alignment")
    for section, values in changes.items():
        cfg[section].update(values)
    return cfg


def stage_b(scratch):
    from Weights_Generation.common import load_tensor
    from Weights_Generation.evaluate import evaluate
    from Weights_Generation.train import train

    variants = {
        "residual_per_layer": {},
        "deepweightflow_pca_global": dict(
            model=dict(architecture="deepweightflow_mlp"),
            data=dict(normalization="global"),
            pca=dict(enabled=True, n_components=16, oversampling=8),
        ),
        "aligned_absolute": dict(
            data=dict(use_residual_weights=False, normalization="per_parameter"),
            alignment=dict(enabled=True, max_iterations=2),
        ),
    }
    result = {}
    for name, change in variants.items():
        cfg = flow_config(scratch, name, **change)
        train(cfg)
        ckpt = load_tensor(scratch / name / "latest.pt")
        summary_dir = scratch / name / "evaluation"
        evaluate(scratch / name / "best.pt", summary_dir, "cpu")
        summary = json.loads((summary_dir / "summary.json").read_text())
        result[name] = dict(
            history=[{k: v for k, v in row.items() if k != "seconds"} for row in ckpt["history"]],
            preprocessing=ckpt["preprocessing"],
            ema=ckpt["ema"],
            field=ckpt["field"],
            dataset_statistics=ckpt["dataset_statistics"],
            split_id=ckpt["split_id"],
            evaluation=summary,
        )
    return result


def generation(scratch):
    from Retrieval.models.generated_retriever import initial_noise
    from Weights_Generation.common import load_tensor
    from Weights_Generation.utils.checkpointing import load_generator

    val = load_tensor(ROOT / "Retrieval/outputs/features/val.pt")
    q, ids = val["queries"][:4], val["query_ids"][:4]
    result = {}
    for path in (
        "Weights_Generation/outputs/semantic_full/best.pt",
        "Weights_Generation/outputs/pca_flow/best.pt",
        "Weights_Generation/outputs/deepweightflow/best.pt",
    ):
        model, ckpt = load_generator(ROOT / path, torch.device("cpu"))
        std = ckpt["config"]["flow_matching"]["source_std"]
        noise = initial_noise(ids, 3, model.dim, 42, std, torch.device("cpu"))
        euler = model.generate(q, 3, 5, "euler", initial_noise=noise)
        rk4, path_rk4 = model.generate(q, 3, 3, "rk4", initial_noise=noise, trajectory=True)
        result[path] = dict(noise=noise, euler=euler, rk4=rk4, rk4_trajectory=path_rk4)
    return result


# ---------------------------------------------------------------- Stage C


def stage_c(scratch):
    from Retrieval.data import cache_split
    from Retrieval.evaluation.comparison import bootstrap_intervals, paired_intervals, recall_hits
    from Retrieval.evaluation.experiment import defaults, run_group, shuffle_queries
    from Retrieval.models.generated_retriever import Retriever
    from Retrieval.utils.indexing import GalleryIndex
    from Weights_Generation.common import read_config

    # Multithreaded CPU GEMMs change reduction order between runs (~1e-8, enough to
    # flip a near-tie rank). One thread makes this section bitwise reproducible.
    torch.set_num_threads(1)
    cfg = read_config(ROOT / "Retrieval/configs/retrieval.yaml")
    cfg["execution"]["device"] = "cpu"
    rt = Retriever(cfg)
    data = cache_split(cfg, "val")
    rows = torch.randperm(len(data["queries"]), generator=torch.Generator().manual_seed(0))[:256]
    rows = rows.sort().values
    base = dict(defaults(cfg, getattr(rt, "alpha", None)), pool=100)
    plans = []
    for mode in ("exhaustive", "two_stage"):
        for i in range(1, 10):
            if i == 6 and not rt.null_trained:
                continue
            plan = dict(base, method=f"B{i}", mode=mode)
            if i == 7:
                plan["k"] = 1
            plans.append(plan)
    result = dict(rows=rows, plans=plans, groups=[])
    for item, ranks in run_group(rt, data, rows, plans, 42, measure_diversity=True, keep_ranks=True):
        result["groups"].append(dict(record=item, ranks=ranks))

    q, ids = data["queries"][rows[:8]], data["query_ids"][rows[:8]]
    images = data["images"]
    retrieved = {}
    for mode, individual in (("exhaustive", False), ("two_stage", False), ("two_stage", True)):
        c = deepcopy(cfg)
        c["retrieval"].update(mode=mode, candidate_pool_size=50)
        engine = Retriever(c, stage=rt.stage)
        out = engine.retrieve(q, ids, images, seed=42, top_k=10, individual=individual)
        retrieved[f"{mode}_individual_{individual}"] = out
    result["retrieve"] = retrieved
    result["faiss_search"] = GalleryIndex(images, "faiss").search(q, 50, 1024)
    result["torch_search"] = GalleryIndex(images, "torch").search(q, 50, 1024)
    result["shuffle"] = shuffle_queries(q, 42)

    # Paired statistics on the saved semantic test ranks.
    test = cache_split(cfg, "test")
    folder = ROOT / "Retrieval/outputs/semantic_full/comparison"
    seeds = [42, 43, 44]
    ranks = {}
    for seed in seeds:
        with np.load(folder / f"test_{seed}.npz") as arrays:
            for name in arrays.files:
                ranks[name, seed] = arrays[name]
    pairs = [("semantic_B8", "original_B8"), ("semantic_B8", "CLIP")]
    positives = test["positives"].numpy()
    unseen = np.zeros(len(positives), dtype=bool)
    unseen[::3] = True
    result["paired_all"] = paired_intervals(ranks, positives, len(test["images"]), pairs, seeds)
    result["paired_masked"] = paired_intervals(
        ranks, positives, len(test["images"]), pairs, seeds, mask=unseen, subset="unseen"
    )
    delta = 100 * np.mean(
        [recall_hits(ranks["semantic_B8", s]) - recall_hits(ranks["CLIP", s]) for s in seeds], 0
    )
    result["bootstrap_1329"] = bootstrap_intervals(
        delta[None], positives, positives.max() + 1, np.random.default_rng(1329)
    )
    return result


SECTIONS = dict(
    stage_a_original=stage_a_original,
    stage_a_semantic=stage_a_semantic,
    stage_a_analysis=stage_a_analysis,
    stage_b=stage_b,
    generation=generation,
    stage_c=stage_c,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "tests/golden/old.pt")
    parser.add_argument("--only", nargs="*", choices=list(SECTIONS))
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    results = torch.load(args.out, weights_only=True) if args.only and args.out.exists() else {}
    with tempfile.TemporaryDirectory() as tmp:
        scratch = args.scratch or Path(tmp)
        scratch.mkdir(parents=True, exist_ok=True)
        for name in args.only or SECTIONS:
            print(f"== {name}", flush=True)
            torch.manual_seed(0)
            results[name] = clean(SECTIONS[name](scratch / name))
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(results, args.out)
    print(f"Saved {sorted(results)} to {args.out}")


if __name__ == "__main__":
    main()
