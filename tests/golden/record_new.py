"""Record the golden sections with the refactored package; compare with old.pt.

    conda run -n weightflow python tests/golden/record_new.py --out tests/golden/new.pt
    conda run -n weightflow python tests/golden/compare.py tests/golden/old.pt tests/golden/new.pt

Same section names, keys, sizes and seeds as record_old.py. Sections whose stage has not
moved into ``weightflow`` yet reuse record_old.py's functions.
"""

import argparse
from copy import deepcopy
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_old as old  # noqa: E402

import json  # noqa: E402

from weightflow.io import load_tensor, read_config  # noqa: E402
from weightflow.mlp import RetrievalMLP, flatten, parameter_spec  # noqa: E402

ROOT, FEATURES, SMALL_MANIFEST, TRAIN_ONLY = (
    old.ROOT,
    old.FEATURES,
    old.SMALL_MANIFEST,
    old.TRAIN_ONLY,
)


def stage_a_original(scratch):
    from weightflow.teachers.build import normalization, partition, single_shard
    from weightflow.teachers.sampling import candidate_pools

    base = read_config(ROOT / "Dataset_Creation/configs/stage_a.yaml")
    base["teacher"]["optimization_steps"] = 8
    base["training"].update(device="cpu", teacher_batch_size=8)
    features = load_tensor(FEATURES)
    images = features["image_embeddings"]
    selected = torch.tensor([0, 5, 1000, 77777])
    validation = torch.tensor([False, True, False, False])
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
        shard = single_shard(
            cfg, context, selected, validation, relevance, features, images, model,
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
    result["normalization_two_shards"] = normalization(shards, manifest["reference_weights"])
    return result


def stage_a_analysis(scratch):
    from weightflow.teachers.analysis import analyze_single

    return dict(summary=analyze_single(SMALL_MANIFEST, scratch / "stage_a_analysis"))


def stage_a_semantic(scratch):
    from weightflow.teachers.build import semantic_shard
    from weightflow.teachers.mining import mine

    cfg = read_config(ROOT / "Dataset_Creation_v2/configs/multi_positive_train_only.yaml")
    features = load_tensor(FEATURES)
    manifest = load_tensor(TRAIN_ONLY / "manifest.pt")
    mined = load_tensor(TRAIN_ONLY / "neighbors.pt")
    training = deepcopy(manifest["metadata"]["config"])
    training["teacher"]["optimization_steps"] = 8
    training["training"].update(device="cpu", teacher_batch_size=8)
    gallery = mined["gallery"]
    z = features["image_embeddings"][gallery]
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
        data = semantic_shard(c, context, mined, features, gallery, 0, 3, model, z)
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

    small = deepcopy(cfg)
    small["dataset"]["max_queries"] = 16
    small["semantic_mining"]["cache_neighbors"] = False
    mined_small = mine(small, features, manifest, "golden", scratch / "mining")
    result["mining"] = {k: v for k, v in mined_small.items() if k != "gallery"}
    result["mining"]["gallery_size"] = len(mined_small["gallery"])
    return result


def stage_b(scratch):
    from weightflow.flow.evaluate import evaluate
    from weightflow.flow.train import train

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
        cfg = old.flow_config(scratch, name, **change)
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
    from weightflow.flow.models import load_generator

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


SECTIONS = dict(
    old.SECTIONS,
    stage_a_original=stage_a_original,
    stage_a_semantic=stage_a_semantic,
    stage_a_analysis=stage_a_analysis,
    stage_b=stage_b,
    generation=generation,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "tests/golden/new.pt")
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
            results[name] = old.clean(SECTIONS[name](scratch / name))
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(results, args.out)
    print(f"Saved {sorted(results)} to {args.out}")


if __name__ == "__main__":
    main()
