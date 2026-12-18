import fcntl
import json
import platform

import numpy as np
import torch
from tqdm import tqdm

from src.data.sampling import candidate_pools
from src.data.weights import normalization
from src.models.parameter_spec import flatten, parameter_spec
from src.models.retrieval_mlp import RetrievalMLP
from src.training.teacher_trainer import train_batch
from src.utils.io import device_for, digest, file_digest, load_tensor, path_of, save_tensor


def validate(config):
    t, s, ds = config["teacher"], config["sampling"], config["dataset"]
    if not t["shared_initialization"] or t["optimizer"].lower() != "adam":
        raise ValueError("This pipeline requires shared initialization and Adam")
    if (
        min(
            t["temperature"],
            t["learning_rate"],
            t["optimization_steps"],
            t["num_models_per_query"],
            config["training"]["teacher_batch_size"],
            config["storage"]["queries_per_shard"],
            config["evaluation"]["probe_size"],
            config["evaluation"]["top_k"],
        )
        <= 0
    ):
        raise ValueError("Temperatures, learning rate, sizes and step counts must be positive")
    if t["initialization_regularization"] < 0 or t["initialization_noise_std"] < 0:
        raise ValueError("Regularization and initialization noise must be nonnegative")
    if s["max_positives_per_step"] is not None and s["max_positives_per_step"] < 1:
        raise ValueError("At least one positive per step is required")
    if not 0 < ds["validation_fraction"] < 1 or (
        ds["max_queries"] is not None and ds["max_queries"] < 2
    ):
        raise ValueError(
            "Select at least two queries and a validation fraction between zero and one"
        )


def partition(primary, fraction, rng):
    groups = np.unique(primary)
    if len(groups) < 2:
        raise ValueError(
            "At least two distinct associated images are required for grouped validation"
        )
    n = min(len(groups) - 1, max(1, round(len(groups) * fraction)))
    return torch.from_numpy(np.isin(primary, rng.choice(groups, n, replace=False)))


def query_positives(features, selected, relevance):
    image_ids = features["image_ids"].tolist()
    by_id = {i: k for k, i in enumerate(image_ids)}
    result = []
    for index in selected:
        primary = features["caption_to_image"][index].item()
        extra = relevance.get(str(features["caption_ids"][index].item()), [])
        try:
            result.append(np.unique([primary, *(by_id[i] for i in extra)]))
        except KeyError as exc:
            raise ValueError(
                f"Explicit positive image {exc} is outside the cached training split"
            ) from exc
    return result


def make_shard(
    config, context, selected, validation, relevance, features, images, model, probe_indices
):
    seed = config["training"]["seed"]
    m = config["teacher"]["num_models_per_query"]
    batch = config["training"]["teacher_batch_size"]
    queries = features["query_embeddings"][selected].to(images.device)
    qids = features["caption_ids"][selected]
    image_ids = features["image_ids"]
    positives = query_positives(features, selected, relevance)
    pools = []
    # Bound the similarity workspace independently of output shard size.
    for start in range(0, len(selected), batch):
        similarities = (queries[start : start + batch] @ images.T).cpu().numpy()
        for i, scores in enumerate(similarities, start):
            rng = np.random.default_rng([seed, int(qids[i]), 11])
            pools.append(
                candidate_pools(
                    scores,
                    positives[i],
                    config["sampling"],
                    config["evaluation"]["num_negatives"],
                    rng,
                )
            )
    vectors, masks, stats, resources = [], [], {}, []
    ref = context["reference_weights"].to(images.device)
    for start in range(0, len(selected) * m, batch):
        flat = np.arange(start, min(start + batch, len(selected) * m))
        q, replica = np.divmod(flat, m)
        keys = list(zip(qids[q].tolist(), replica.tolist()))
        w, mask, metrics, usage = train_batch(
            model,
            context["parameter_spec"],
            ref,
            images,
            queries[q],
            [pools[i] for i in q],
            keys,
            probe_indices,
            config,
        )
        vectors.append(w)
        masks.append(mask)
        resources.append(usage)
        for key, value in metrics.items():
            stats.setdefault(key, []).append(value)
    weights = torch.cat(vectors).reshape(len(selected), m, -1)
    diagnostics = {
        k: torch.cat(parts).reshape(len(selected), m, *parts[0].shape[1:])
        for k, parts in stats.items()
    }
    return dict(
        **context,
        weights=weights,
        weight_residuals=weights - context["reference_weights"],
        query_embeddings=queries.cpu(),
        query_ids=qids,
        captions=[features["captions"][i] for i in selected.tolist()],
        associated_image_ids=image_ids[features["caption_to_image"][selected]],
        positive_image_ids=[image_ids[p].tolist() for p in positives],
        evaluation_negative_ids=torch.stack([image_ids[p.evaluation] for p in pools]),
        validation_mask=validation,
        teacher_valid_mask=torch.cat(masks).reshape(-1, m),
        diagnostics=diagnostics,
        batch_resources=resources,
    )


def assemble(directory, entries, context, consolidate):
    def shards():
        for entry in entries:
            data = load_tensor(directory / entry["path"])
            if data["metadata"]["run_id"] != context["metadata"]["run_id"]:
                raise ValueError("Incompatible checkpoint. Select a new storage directory.")
            yield data

    header = dict(context, shards=entries, normalization=normalization(shards()))
    keys = [
        "teacher_valid_mask",
        "validation_mask",
        "query_ids",
        "query_embeddings",
        "associated_image_ids",
    ]
    parts = {k: [] for k in keys}
    positive, captions = [], []
    for data in shards():
        for k in keys:
            parts[k].append(data[k])
        positive.extend(data["positive_image_ids"])
        captions.extend(data["captions"])
    header.update(
        {k: torch.cat(v) for k, v in parts.items()}, positive_image_ids=positive, captions=captions
    )
    save_tensor(header, directory / "manifest.pt")
    if consolidate:
        data = dict(header)
        for k in ["weights", "weight_residuals", "evaluation_negative_ids"]:
            data[k] = torch.cat([s[k] for s in shards()])
        data["diagnostics"] = {
            k: torch.cat([s["diagnostics"][k] for s in shards()])
            for k in next(shards())["diagnostics"]
        }
        data["batch_resources"] = [r for s in shards() for r in s["batch_resources"]]
        save_tensor(data, directory / "weights.pt")


def build(config):
    validate(config)
    directory = path_of(config["storage"]["directory"])
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _build(config, directory)


def _build(config, directory):
    path = path_of(config["storage"]["features"])
    features = load_tensor(path)
    ds, teacher = config["dataset"], config["teacher"]
    meta = features["metadata"]
    if (meta["backbone"], meta["pretrained"], meta["include_restval"]) != (
        config["clip"]["backbone"],
        config["clip"]["pretrained"],
        ds["include_restval"],
    ):
        raise ValueError("Feature cache and requested encoder or training split differ")
    relevance = {}
    if ds["relevance"]:
        with path_of(ds["relevance"]).open() as stream:
            relevance = json.load(stream)
    seed = config["training"]["seed"]
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    device = device_for(config["training"]["device"])
    devices = config["training"].get("cuda_devices", [])
    if devices:
        if device.type != "cuda" or any(i < 0 or i >= torch.cuda.device_count() for i in devices):
            raise ValueError(f"Requested CUDA devices {devices} are unavailable")
        if len({torch.cuda.get_device_name(i) for i in devices}) != 1:
            raise ValueError("Use matching GPU models for reproducible parallel shards")
        torch.cuda.set_device(devices[0])
    images = features["image_embeddings"]
    model = RetrievalMLP(images.shape[-1], teacher["hidden_dims"])
    spec = parameter_spec(model)
    ref = flatten(dict(model.named_parameters()), spec).detach().cpu()
    count = min(ds["max_queries"] or len(features["caption_ids"]), len(features["caption_ids"]))
    selected = torch.randperm(
        len(features["caption_ids"]), generator=torch.Generator().manual_seed(seed)
    )[:count]
    validation = partition(
        features["caption_to_image"][selected].numpy(),
        ds["validation_fraction"],
        np.random.default_rng([seed, 12]),
    )
    probe = np.random.default_rng([seed, 13]).choice(
        len(images), min(config["evaluation"]["probe_size"], len(images)), replace=False
    )
    if config["evaluation"]["top_k"] > len(probe):
        raise ValueError("top_k exceeds the available probe count")
    fingerprint = file_digest(path)
    metadata = dict(
        format_version=1,
        config=config,
        features_sha256=fingerprint,
        encoder=meta,
        torch_version=str(torch.__version__),
        numpy_version=np.__version__,
        python=platform.python_version(),
        device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        interpretation="Oracle diagnostics with known training positives and held-out negatives",
    )
    metadata["run_id"] = digest([metadata, digest(relevance), ref.tolist()])
    context = dict(
        metadata=metadata,
        reference_weights=ref,
        parameter_spec=spec,
        probe_image_ids=features["image_ids"][probe],
    )
    # Check before writing even if a changed shard width generates different filenames.
    existing = next((directory / "shards").glob("*.pt"), None)
    if existing is not None and load_tensor(existing)["metadata"]["run_id"] != metadata["run_id"]:
        raise ValueError(f"Incompatible run in {directory}. Choose a new output directory.")
    width = config["storage"]["queries_per_shard"]
    entries = []
    for start in range(0, count, width):
        stop = min(start + width, count)
        relative = f"shards/{start:08d}-{stop:08d}.pt"
        entries.append(dict(start=start, stop=stop, path=relative))
    args = (config, directory, entries, context, selected, validation, relevance, probe)
    if devices:
        torch.multiprocessing.spawn(_cuda_worker, args=(devices, *args), nprocs=len(devices))
    else:
        _write_shards(device, *args, features=features)
    assemble(directory, entries, context, config["storage"]["consolidate"])
    print(f"Completed {count} queries × {teacher['num_models_per_query']} teachers in {directory}")


def _write_shards(
    device,
    config,
    directory,
    entries,
    context,
    selected,
    validation,
    relevance,
    probe,
    *,
    features=None,
):
    if features is None:
        features = load_tensor(path_of(config["storage"]["features"]))
    images = features["image_embeddings"].to(device)
    model = RetrievalMLP(images.shape[-1], config["teacher"]["hidden_dims"]).to(device)
    probe_indices = torch.tensor(probe, device=device)
    for entry in tqdm(entries, desc=f"query shards ({device})", mininterval=30):
        start, stop, relative = entry["start"], entry["stop"], entry["path"]
        target = directory / relative
        if target.exists():
            old = load_tensor(target)
            if old["metadata"]["run_id"] != context["metadata"]["run_id"] or not torch.equal(
                old["query_ids"], features["caption_ids"][selected[start:stop]]
            ):
                raise ValueError(f"Incompatible shard {target}. Choose a new output directory.")
        else:
            data = make_shard(
                config,
                context,
                selected[start:stop],
                validation[start:stop],
                relevance,
                features,
                images,
                model,
                probe_indices,
            )
            save_tensor(data, target)


def _cuda_worker(worker, devices, config, directory, entries, *args):
    device = torch.device("cuda", devices[worker])
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    _write_shards(device, config, directory, entries[worker :: len(devices)], *args)
