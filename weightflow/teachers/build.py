"""One resumable shard builder for single-positive and semantic teacher datasets.

A build writes ``shards/<start>-<stop>.pt`` (one per ``queries_per_shard`` captions) and a
``manifest.pt`` with every shard's index, metadata and normalization moments. Shards
already on disk are reused if their run fingerprint and caption IDs match; several CUDA
devices (``training.cuda_devices``) each write every n-th shard.
"""

import fcntl
import json
import platform
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from weightflow.io import (
    REPO_ROOT,
    device_for,
    digest,
    file_digest,
    load_tensor,
    path_of,
    save_tensor,
)
from weightflow.mlp import RetrievalMLP, flatten, parameter_spec
from weightflow.teachers.mining import mine
from weightflow.teachers.sampling import candidate_pools
from weightflow.teachers.trainer import train_teachers

__all__ = [
    "validate",
    "partition",
    "query_positives",
    "Moments",
    "normalization",
    "single_shard",
    "semantic_shard",
    "assemble",
    "build_single",
    "build_semantic",
    "semantic_inputs",
    "semantic_training_config",
]

# Settings that choose where a build runs, not what it computes. New run fingerprints
# ignore them, so a partial build can resume on other devices (results are identical:
# every teacher has its own RNG stream).
EXECUTION_FIELDS = ("device", "cuda_devices", "num_threads")
SEMANTIC_LISTS = (
    "semantic_positive_ids",
    "semantic_confidences",
    "training_confidences",
    "heldout_positive_ids",
)
MANIFEST_TENSORS = (
    "teacher_valid_mask",
    "validation_mask",
    "query_ids",
    "query_embeddings",
    "associated_image_ids",
)


# ---------------------------------------------------------------- configuration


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


def _without(config, fields):
    config = deepcopy(config)
    for field in fields:
        config["training"].pop(field, None)
    return config


def choose_run_id(directory, new, legacy):
    """Return the fingerprint of the build already in ``directory``, else ``new``.

    ``legacy`` is the pre-refactor fingerprint (it included execution settings);
    builds started with it keep it so their shards and caches stay valid.
    """
    directory = Path(directory)
    shard = next((directory / "shards").glob("*.pt"), None)
    if shard is not None:
        stored = load_tensor(shard)["metadata"]["run_id"]
    elif (directory / "neighbors.pt").exists():
        stored = load_tensor(directory / "neighbors.pt")["signature"]
    else:
        return new
    if stored not in (new, legacy):
        raise ValueError(f"Incompatible run in {directory}. Choose a new output directory.")
    return stored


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


# ---------------------------------------------------------------- normalization


class Moments:
    """Merge per-shard central moments of training teachers in float64."""

    def __init__(self):
        self.count = 0
        self.mean = self.m2 = None

    def add(self, data):
        mask = data["teacher_valid_mask"] & ~data["validation_mask"][:, None]
        samples = data["weights"][mask].double()
        if not len(samples):
            return
        variance, center = torch.var_mean(samples, dim=0, correction=0)
        n, count = len(samples), self.count
        if count:
            delta = center - self.mean
            self.m2 += variance * n + delta.square() * count * n / (count + n)
            self.mean += delta * n / (count + n)
        else:
            self.mean, self.m2 = center, variance * n
        self.count += n

    def result(self, reference):
        if not self.count:
            raise ValueError("No valid training teachers for normalization")
        # Residuals have the same variance as weights.
        return dict(
            count=self.count,
            weights_mean=self.mean.float(),
            weight_residuals_mean=(self.mean - reference).float(),
            std=(self.m2 / self.count).sqrt().float(),
        )


def normalization(shards, reference):
    moments = Moments()
    for data in shards:
        moments.add(data)
    return moments.result(reference)


# ---------------------------------------------------------------- shards


def _similarities(queries, images, chunk):
    # Bound the similarity workspace independently of output shard size. The chunk also
    # fixes matmul shapes, hence near-tie order in the hard-negative ranking.
    for start in range(0, len(queries), chunk):
        yield from (queries[start : start + chunk] @ images.T).cpu().numpy()


def fit_queries(config, context, queries, query_ids, pools, images, model, **supervision):
    """Train ``num_models_per_query`` teachers for every query, in bounded batches.

    ``supervision`` is passed to ``train_teachers``; ``confidence`` is per query.
    Return weights [arms, Q, M, P], valid [arms, Q, M], curves [arms, Q, M, steps],
    diagnostics {name: [Q, M, ...]} or None, and per-batch resources.
    """
    m = config["teacher"]["num_models_per_query"]
    arms = 2 if supervision.get("control") else 1
    batch = max(1, config["training"]["teacher_batch_size"] // arms)
    confidence = supervision.pop("confidence", None)
    reference = context["reference_weights"].to(images.device)
    n = len(queries)
    parts = []
    for start in range(0, n * m, batch):
        q, replica = np.divmod(np.arange(start, min(start + batch, n * m)), m)
        parts.append(
            train_teachers(
                model,
                context["parameter_spec"],
                reference,
                images,
                queries[q],
                [pools[i] for i in q],
                list(zip(query_ids[q].tolist(), replica.tolist())),
                config,
                confidence=None if confidence is None else [confidence[i] for i in q],
                **supervision,
            )
        )
    diagnostics = None
    if parts[0].diagnostics is not None:
        diagnostics = {
            k: torch.cat([p.diagnostics[k] for p in parts]).reshape(n, m, *v.shape[1:])
            for k, v in parts[0].diagnostics.items()
        }
    return dict(
        weights=torch.cat([p.weights for p in parts], 1).reshape(arms, n, m, -1),
        valid=torch.cat([p.valid for p in parts], 1).reshape(arms, n, m),
        curves=torch.cat([p.curves for p in parts], 1).reshape(arms, n, m, -1),
        diagnostics=diagnostics,
        resources=[p.resources for p in parts],
    )


def single_shard(
    config, context, selected, validation, relevance, features, images, model, probe_indices
):
    """Single-positive teachers (plus explicit ``relevance`` positives) with diagnostics."""
    seed = config["training"]["seed"]
    queries = features["query_embeddings"][selected].to(images.device)
    qids = features["caption_ids"][selected]
    image_ids = features["image_ids"]
    positives = query_positives(features, selected, relevance)
    chunk = config["training"]["teacher_batch_size"]
    pools = [
        candidate_pools(
            scores,
            positives[i],
            config["sampling"],
            config["evaluation"]["num_negatives"],
            np.random.default_rng([seed, int(qids[i]), 11]),
        )
        for i, scores in enumerate(_similarities(queries, images, chunk))
    ]
    fit = fit_queries(config, context, queries, qids, pools, images, model, probe_indices=probe_indices)
    weights = fit["weights"][0]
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
        teacher_valid_mask=fit["valid"][0],
        diagnostics=fit["diagnostics"],
        batch_resources=fit["resources"],
    )


def semantic_shard(cfg, ctx, mined, f, gallery, start, stop, model, z):
    """Semantic teachers for mined queries ``start:stop`` against gallery embeddings ``z``.

    Held-out pseudo-positives are excluded from training positives and from every
    negative pool. With ``teacher.train_matched_controls`` the shard also stores
    ``baseline_weights`` from the matched single-positive arm.
    """
    training_config = ctx["metadata"]["config"]
    mining_config = cfg["semantic_mining"]
    seed = training_config["training"]["seed"]
    local = torch.full((len(f["image_ids"]),), -1)
    local[gallery] = torch.arange(len(gallery))
    selected = mined["selected"][start:stop]
    queries = f["query_embeddings"][selected].to(z.device)
    query_ids = f["caption_ids"][selected]
    image_ids = f["image_ids"][gallery]
    pools, train_ids, held_ids, all_ids, confidences, full_conf = [], [], [], [], [], []
    chunk = training_config["training"]["teacher_batch_size"]
    for i, similarities in enumerate(_similarities(queries, z, chunk)):
        j = start + i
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
        pool = candidate_pools(
            similarities,
            group,
            training_config["sampling"],
            training_config["evaluation"]["num_negatives"],
            np.random.default_rng([seed, int(query_ids[i]), 11]),
        )
        pool.positives = group[~held]  # held-out images already excluded from all negative pools
        pools.append(pool)
        train_ids.append(image_ids[pool.positives].tolist())
        all_ids.append(image_ids[group].tolist())
        held_ids.append(image_ids[group[held]].tolist())
    control = cfg["teacher"].get("train_matched_controls", True)
    fit = fit_queries(
        training_config, ctx, queries, query_ids, pools, z, model,
        confidence=confidences, control=control,
    )
    weights = fit["weights"][0].contiguous()
    result = dict(
        **ctx,
        query_ids=query_ids,
        query_embeddings=queries.cpu(),
        weights=weights,
        weight_residuals=weights - ctx["reference_weights"],
        teacher_valid_mask=fit["valid"][0],
        associated_image_ids=torch.tensor([g[0] for g in all_ids]),
        captions=[f["captions"][i] for i in selected],
        positive_image_ids=train_ids,
        semantic_positive_ids=all_ids,
        semantic_confidences=full_conf,
        training_confidences=[confidence.tolist() for confidence in confidences],
        heldout_positive_ids=held_ids,
        evaluation_negative_ids=torch.stack([image_ids[pool.evaluation] for pool in pools]),
        initial_final_losses=torch.stack((fit["curves"][..., 0], fit["curves"][..., -1])),
        batch_resources=fit["resources"],
    )
    if control:
        result["baseline_weights"] = fit["weights"][1].contiguous()
        result["baseline_valid_mask"] = fit["valid"][1]
    return result


# ---------------------------------------------------------------- shard scheduling


def shard_entries(count, width):
    return [
        dict(start=start, stop=min(start + width, count), path=f"shards/{start:08d}-{min(start + width, count):08d}.pt")
        for start in range(0, count, width)
    ]


def _existing(target, run_id, query_ids):
    if not target.exists():
        return False
    old = load_tensor(target)
    if old["metadata"]["run_id"] != run_id or not torch.equal(old["query_ids"], query_ids):
        raise ValueError(f"Incompatible shard {target}. Choose a new output directory.")
    return True


def _check_devices(device, devices):
    if not devices:
        return
    if device.type != "cuda" or any(i < 0 or i >= torch.cuda.device_count() for i in devices):
        raise ValueError(f"Requested CUDA devices {devices} are unavailable")
    if len({torch.cuda.get_device_name(i) for i in devices}) != 1:
        raise ValueError("Use matching GPU models for reproducible parallel shards")
    torch.cuda.set_device(devices[0])


def _run(job, entries, device, devices, state=None):
    if devices:
        torch.multiprocessing.spawn(_worker, args=(job, entries, devices), nprocs=len(devices))
    else:
        job.write(device, entries, job.load() if state is None else state)


def _worker(rank, job, entries, devices):
    device = torch.device("cuda", devices[rank])
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    job.write(device, entries[rank :: len(devices)], job.load())


@contextmanager
def _locked(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def assemble(directory, entries, context, consolidate, lists=()):
    """Write ``manifest.pt`` (and ``weights.pt`` if ``consolidate``) in one pass over shards."""
    moments = Moments()
    tensors = {k: [] for k in MANIFEST_TENSORS}
    collected = {k: [] for k in ("positive_image_ids", "captions", *lists)}
    packed = dict(weights=[], weight_residuals=[], evaluation_negative_ids=[], diagnostics=[])
    resources = []
    for entry in entries:
        data = load_tensor(directory / entry["path"])
        if data["metadata"]["run_id"] != context["metadata"]["run_id"]:
            raise ValueError("Incompatible checkpoint. Select a new storage directory.")
        moments.add(data)
        for k in tensors:
            tensors[k].append(data[k])
        for k in collected:
            collected[k].extend(data[k])
        if consolidate:
            for k in packed:
                packed[k].append(data[k])
            resources.extend(data["batch_resources"])
    header = dict(
        context, shards=entries, normalization=moments.result(context["reference_weights"])
    )
    header.update({k: torch.cat(v) for k, v in tensors.items()}, **collected)
    save_tensor(header, directory / "manifest.pt")
    if consolidate:
        diagnostics = packed.pop("diagnostics")
        data = dict(header, **{k: torch.cat(v) for k, v in packed.items()})
        data["diagnostics"] = {k: torch.cat([d[k] for d in diagnostics]) for k in diagnostics[0]}
        data["batch_resources"] = resources
        save_tensor(data, directory / "weights.pt")


# ---------------------------------------------------------------- single-positive build


@dataclass
class _SingleJob:
    config: dict
    directory: Path
    context: dict
    selected: torch.Tensor
    validation: torch.Tensor
    relevance: dict
    probe: np.ndarray

    def load(self):
        return load_tensor(path_of(self.config["storage"]["features"]))

    def write(self, device, entries, features):
        images = features["image_embeddings"].to(device)
        model = RetrievalMLP(images.shape[-1], self.config["teacher"]["hidden_dims"]).to(device)
        probe_indices = torch.tensor(self.probe, device=device)
        run_id = self.context["metadata"]["run_id"]
        for entry in tqdm(entries, desc=f"query shards ({device})", mininterval=30):
            span = slice(entry["start"], entry["stop"])
            target = self.directory / entry["path"]
            if _existing(target, run_id, features["caption_ids"][self.selected[span]]):
                continue
            data = single_shard(
                self.config,
                self.context,
                self.selected[span],
                self.validation[span],
                self.relevance,
                features,
                images,
                model,
                probe_indices,
            )
            save_tensor(data, target)


def build_single(config):
    """Build the original single-positive Stage A dataset described by ``config``."""
    validate(config)
    directory = path_of(config["storage"]["directory"])
    with _locked(directory):
        _build_single(config, directory)


def _build_single(config, directory):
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
    _check_devices(device, devices)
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
    metadata = dict(
        format_version=1,
        config=config,
        features_sha256=file_digest(path),
        encoder=meta,
        torch_version=str(torch.__version__),
        numpy_version=np.__version__,
        python=platform.python_version(),
        device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        interpretation="Oracle diagnostics with known training positives and held-out negatives",
    )
    tail = [digest(relevance), ref.tolist()]
    fingerprint = {k: v for k, v in metadata.items() if k not in ("device", "gpu")}
    fingerprint["config"] = _without(config, EXECUTION_FIELDS)
    metadata["run_id"] = choose_run_id(
        directory, digest([fingerprint, *tail]), digest([metadata, *tail])
    )
    context = dict(
        metadata=metadata,
        reference_weights=ref,
        parameter_spec=spec,
        probe_image_ids=features["image_ids"][probe],
    )
    entries = shard_entries(count, config["storage"]["queries_per_shard"])
    job = _SingleJob(config, directory, context, selected, validation, relevance, probe)
    _run(job, entries, device, devices, state=features)
    assemble(directory, entries, context, config["storage"]["consolidate"])
    print(f"Completed {count} queries × {teacher['num_models_per_query']} teachers in {directory}")


# ---------------------------------------------------------------- semantic build


def semantic_inputs(cfg, out):
    """Load features and the source single-positive manifest; return (f, h, run_id)."""
    ds = cfg["dataset"]
    f = load_tensor(REPO_ROOT / ds["features"])
    h = load_tensor(REPO_ROOT / ds["original_manifest"])
    if (
        f["metadata"] != h["metadata"]["encoder"]
        or file_digest(REPO_ROOT / ds["features"]) != h["metadata"]["features_sha256"]
    ):
        raise ValueError("Source features differ from the original teacher cache")
    source = h["metadata"]["run_id"]
    new = digest([_without(cfg, EXECUTION_FIELDS), source, "semantic-v2.1"])
    legacy = digest([_without(cfg, ("cuda_devices",)), source, "semantic-v2.1"])
    return f, h, choose_run_id(out, new, legacy)


def semantic_training_config(cfg, source, out):
    """Reuse the source dataset's teacher settings, with the semantic overrides."""
    training_config = deepcopy(source["metadata"]["config"])
    teacher = training_config["teacher"]
    teacher["num_models_per_query"] = cfg["teacher"]["num_models_per_query"]
    if "optimization_steps" in cfg["teacher"]:
        teacher["optimization_steps"] = cfg["teacher"]["optimization_steps"]
    training_config["training"].update(
        cfg["training"], cuda_devices=list(cfg["training"].get("cuda_devices", []))
    )
    training_config["dataset"].update(
        max_queries=cfg["dataset"]["max_queries"],
        include_restval=cfg["dataset"].get("include_restval", False),
    )
    training_config["storage"].update(directory=str(out), consolidate=False)
    validate(training_config)
    if training_config["sampling"]["max_positives_per_step"] is not None:
        raise ValueError("Semantic training requires every optimization positive at each step")
    return training_config


@dataclass
class _SemanticJob:
    cfg: dict
    out: Path
    context: dict
    validation: torch.Tensor

    def load(self):
        ds = self.cfg["dataset"]
        f = load_tensor(REPO_ROOT / ds["features"])
        h = load_tensor(REPO_ROOT / ds["original_manifest"])
        return f, mine(self.cfg, f, h, self.context["metadata"]["run_id"], self.out)

    def write(self, device, entries, state):
        f, mined = state
        gallery = mined["gallery"]
        z = f["image_embeddings"][gallery].to(device)
        hidden = self.context["metadata"]["config"]["teacher"]["hidden_dims"]
        model = RetrievalMLP(z.shape[1], hidden).to(device)
        run_id = self.context["metadata"]["run_id"]
        selected = mined["selected"]
        for entry in tqdm(entries, desc=f"query shards ({device})", mininterval=30):
            start, stop = entry["start"], entry["stop"]
            target = self.out / entry["path"]
            if _existing(target, run_id, f["caption_ids"][selected[start:stop]]):
                continue
            data = semantic_shard(self.cfg, self.context, mined, f, gallery, start, stop, model, z)
            data["validation_mask"] = self.validation[start:stop]
            save_tensor(data, target)


def build_semantic(cfg, out):
    """Build a semantic multi-positive dataset from ``cfg`` into directory ``out``."""
    out = Path(out)
    with _locked(out):
        features, source, run_id = semantic_inputs(cfg, out)
        mined = mine(cfg, features, source, run_id, out)
        training_config = semantic_training_config(cfg, source, out)
        seed = training_config["training"]["seed"]
        device = device_for(training_config["training"]["device"])
        devices = training_config["training"]["cuda_devices"]
        _check_devices(device, devices)
        gallery = mined["gallery"]
        model = RetrievalMLP(
            features["image_embeddings"].shape[1], training_config["teacher"]["hidden_dims"]
        )
        if parameter_spec(model) != source["parameter_spec"]:
            raise ValueError("Teacher architecture differs from the source dataset")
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
                features_sha256=source["metadata"]["features_sha256"],
                device=str(device),
            ),
            parameter_spec=source["parameter_spec"],
            reference_weights=source["reference_weights"],
            probe_image_ids=features["image_ids"][gallery[probe]],
        )
        entries = shard_entries(len(selected), training_config["storage"]["queries_per_shard"])
        job = _SemanticJob(cfg, out, context, validation)
        _run(job, entries, device, devices, state=(features, mined))
        assemble(out, entries, context, False, SEMANTIC_LISTS)
