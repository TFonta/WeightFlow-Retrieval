"""Fit semantic teachers and matched single-positive controls. Run from any directory."""

from copy import deepcopy
import fcntl
import json

import numpy as np
import torch

from Dataset_Creation_v2.src.utils.io import OUT, HERE, config, inputs, load_tensor, save_tensor
from Dataset_Creation_v2.src.data.semantic_positives import mine
from src.data.sampling import candidate_pools
from src.models.parameter_spec import parameter_spec
from src.models.retrieval_mlp import RetrievalMLP
from src.training.build import assemble, partition, validate
from Dataset_Creation_v2.src.training.teacher_trainer import train_pair
from src.utils.io import device_for


def shard(cfg, ctx, mined, f, gallery, local, start, stop, model, z):
    training_config = ctx["metadata"]["config"]
    mining_config = cfg["semantic_mining"]
    selected = mined["selected"][start:stop]
    queries = f["query_embeddings"][selected].to(z.device)
    query_ids = f["caption_ids"][selected]
    image_ids = f["image_ids"][gallery]
    pools, train_ids, held_ids, all_ids, confidences, full_conf = [], [], [], [], [], []
    similarities = (queries @ z.T).cpu().numpy()
    for i, j in enumerate(range(start, stop)):
        group = local[mined["groups"][j]].numpy()
        assert (group >= 0).all()
        held = np.zeros(len(group), dtype=bool)
        held[mined["heldout_offsets"][j]] = True
        confidence = np.exp(
            (np.array(mined["similarities"][j]) - 1) / mining_config["positive_temperature"]
        )
        confidence[0] = mining_config["original_positive_weight"]
        full_conf.append((confidence / confidence.sum()).tolist())
        confidences.append((confidence[~held] / confidence[~held].sum()).astype(np.float32))
        rng = np.random.default_rng([training_config["training"]["seed"], int(query_ids[i]), 11])
        pool = candidate_pools(
            similarities[i],
            group,
            training_config["sampling"],
            training_config["evaluation"]["num_negatives"],
            rng,
        )
        pool.positives = group[~held]  # held-out images already excluded from all negative pools
        pools.append(pool)
        train_ids.append(image_ids[pool.positives].tolist())
        all_ids.append(image_ids[group].tolist())
        held_ids.append(image_ids[group[held]].tolist())
    replicas = training_config["teacher"]["num_models_per_query"]
    include_control = cfg["teacher"].get("train_matched_controls", True)
    batch = max(
        1, training_config["training"]["teacher_batch_size"] // (2 if include_control else 1)
    )
    reference = ctx["reference_weights"].to(z.device)
    weights, losses = [], []
    for flat in np.array_split(
        np.arange(len(queries) * replicas), int(np.ceil(len(queries) * replicas / batch))
    ):
        query_indices, replica_indices = np.divmod(flat, replicas)
        vectors, diagnostics = train_pair(
            model,
            ctx["parameter_spec"],
            reference,
            z,
            queries[query_indices],
            [pools[i] for i in query_indices],
            [confidences[i] for i in query_indices],
            list(zip(query_ids[query_indices].tolist(), replica_indices.tolist())),
            training_config,
            include_control,
        )
        weights.append(vectors)
        losses.append(diagnostics)
    arms = 2 if include_control else 1
    trained = torch.cat(weights, dim=1).reshape(arms, len(queries), replicas, -1)
    multi = trained[0].contiguous()
    result = dict(
        **ctx,
        query_ids=query_ids,
        query_embeddings=queries.cpu(),
        weights=multi,
        weight_residuals=multi - ctx["reference_weights"],
        teacher_valid_mask=torch.ones(len(queries), replicas, dtype=torch.bool),
        associated_image_ids=torch.tensor([g[0] for g in all_ids]),
        captions=[f["captions"][i] for i in selected],
        positive_image_ids=train_ids,
        semantic_positive_ids=all_ids,
        semantic_confidences=full_conf,
        training_confidences=[confidence.tolist() for confidence in confidences],
        heldout_positive_ids=held_ids,
        evaluation_negative_ids=torch.stack([image_ids[pool.evaluation] for pool in pools]),
        initial_final_losses=torch.cat(losses, dim=2).reshape(2, arms, len(queries), replicas),
    )
    if include_control:
        result["baseline_weights"] = trained[1].contiguous()
    return result


def gpu_worker(rank, cfg, workers):
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    build(cfg, rank, workers)


def build(cfg, rank=None, workers=1):
    features, source_manifest, run_id = inputs(cfg)
    mined = mine(cfg, features, source_manifest, run_id)
    training_config = deepcopy(source_manifest["metadata"]["config"])
    training_config["teacher"]["num_models_per_query"] = cfg["teacher"]["num_models_per_query"]
    if "optimization_steps" in cfg["teacher"]:
        training_config["teacher"]["optimization_steps"] = cfg["teacher"]["optimization_steps"]
    training_config["training"].update(cfg["training"], cuda_devices=[])
    training_config["dataset"].update(
        max_queries=cfg["dataset"]["max_queries"],
        include_restval=cfg["dataset"].get("include_restval", False),
    )
    training_config["storage"].update(directory=str(OUT), consolidate=False)
    validate(training_config)
    if training_config["sampling"]["max_positives_per_step"] is not None:
        raise ValueError("Semantic training requires every optimization positive at each step")
    seed = training_config["training"]["seed"]
    device = device_for(training_config["training"]["device"])
    gallery = mined["gallery"]
    images = features["image_embeddings"][gallery].to(device)
    model = RetrievalMLP(images.shape[1], training_config["teacher"]["hidden_dims"]).to(device)
    assert parameter_spec(model) == source_manifest["parameter_spec"]
    local = torch.full((len(features["image_ids"]),), -1)
    local[gallery] = torch.arange(len(gallery))
    selected = mined["selected"]
    validation = partition(
        features["caption_to_image"][selected].numpy(),
        training_config["dataset"]["validation_fraction"],
        np.random.default_rng([seed, 12]),
    )
    probe = np.random.default_rng([seed, 13]).choice(
        len(gallery), training_config["evaluation"]["probe_size"], replace=False
    )
    context = dict(
        metadata=dict(
            run_id=run_id,
            config=training_config,
            semantic_configuration=cfg,
            encoder=features["metadata"],
            features_sha256=source_manifest["metadata"]["features_sha256"],
            device=str(device),
        ),
        parameter_spec=source_manifest["parameter_spec"],
        reference_weights=source_manifest["reference_weights"],
        probe_image_ids=features["image_ids"][gallery[probe]],
    )
    width = training_config["storage"]["queries_per_shard"]
    pilot = HERE / "outputs"
    previous = {}
    if OUT.name == "stage_a_train_only" and (pilot / "verification.json").exists():
        report = json.loads((pilot / "verification.json").read_text())
        old = load_tensor(pilot / "manifest.pt")
        neighborhoods = load_tensor(pilot / "neighbors.pt")
        count = len(old["query_ids"])
        if not (
            report["status"] == "passed"
            and old["metadata"]["features_sha256"] == context["metadata"]["features_sha256"]
            and old["metadata"]["config"]["teacher"] == training_config["teacher"]
            and old["metadata"]["config"]["training"]["seed"] == seed
            and old["metadata"]["config"]["sampling"] == training_config["sampling"]
            and old["metadata"]["semantic_configuration"]["semantic_mining"]
            == cfg["semantic_mining"]
            and torch.equal(neighborhoods["gallery"], gallery)
            and torch.equal(neighborhoods["selected"], selected[:count])
            and torch.equal(old["probe_image_ids"], context["probe_image_ids"])
            and torch.equal(old["reference_weights"], context["reference_weights"])
        ):
            raise ValueError(
                "Pilot reuse requires matching supervision, gallery, seed and initialization"
            )
        for entry in old["shards"]:
            lo, hi = entry["start"], entry["stop"]
            if all(
                neighborhoods[key][lo:hi] == mined[key][lo:hi]
                for key in ("groups", "heldout_offsets", "similarities")
            ):
                previous[lo] = entry
        del old, neighborhoods
    bounds = sorted(
        {0, len(selected), *range(0, len(selected), width), *(p["stop"] for p in previous.values())}
    )
    if (
        rank is None
        and OUT.name == "stage_a_train_only"
        and device.type == "cuda"
        and torch.cuda.device_count() >= 2
    ):
        torch.multiprocessing.spawn(gpu_worker, args=(cfg, 2), nprocs=2)
    entries = []
    for index, (start, stop) in enumerate(zip(bounds, bounds[1:])):
        path = f"shards/{start:08d}-{stop:08d}.pt"
        entries.append(dict(start=start, stop=stop, path=path))
        if rank is not None and index % workers != rank:
            continue
        if (OUT / path).exists():
            old = load_tensor(OUT / path)
            if old["metadata"]["run_id"] != run_id or not torch.equal(
                old["query_ids"], features["caption_ids"][selected[start:stop]]
            ):
                raise ValueError(f"Incompatible checkpoint {path}")
            continue
        if start in previous and previous[start]["stop"] == stop:
            data = load_tensor(pilot / previous[start]["path"])
            data.pop("baseline_weights")
            data["weights"] = data["weights"].clone()
            data["initial_final_losses"] = data["initial_final_losses"][:, :1].clone()
            data.update(context)
        else:
            data = shard(cfg, context, mined, features, gallery, local, start, stop, model, images)
        data["validation_mask"] = validation[start:stop]
        save_tensor(data, OUT / path)
        print(f"Completed {stop}/{len(selected)} queries", flush=True)
    if rank is not None:
        return
    assemble(OUT, entries, context, False)
    # Stage B consumes the standard manifest. Expose semantic annotations there as well.
    manifest = load_tensor(OUT / "manifest.pt")
    extra = {
        key: []
        for key in (
            "semantic_positive_ids",
            "semantic_confidences",
            "training_confidences",
            "heldout_positive_ids",
        )
    }
    for entry in entries:
        data = load_tensor(OUT / entry["path"])
        for key in extra:
            extra[key].extend(data[key])
    save_tensor(dict(manifest, **extra), OUT / "manifest.pt")


def main():
    torch.set_num_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build(config())
