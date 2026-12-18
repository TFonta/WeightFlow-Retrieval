"""Integration and numerical checks using actual cached COCO data and trained teachers."""

import os
from copy import deepcopy

import numpy as np
import pytest
import torch

from weightflow.io import REPO_ROOT, load_tensor, locate, path_of, read_config
from weightflow.mlp import RetrievalMLP, flatten, unflatten
from weightflow.teachers.sampling import candidate_pools, step_candidates
from weightflow.teachers.trainer import teacher_rng, train_teachers


@pytest.fixture(scope="module", autouse=True)
def workdir():
    """The original Stage A config names its storage relative to ``Dataset_Creation/``."""
    previous = os.getcwd()
    os.chdir(REPO_ROOT / "Dataset_Creation")
    yield
    os.chdir(previous)


@pytest.fixture(scope="module")
def config(pytestconfig):
    torch.set_num_threads(2)
    return read_config(locate(pytestconfig.getoption("--config")))


@pytest.fixture(scope="module")
def features(config):
    return load_tensor(path_of(config["storage"]["features"]))


@pytest.fixture(scope="module")
def directory(config):
    return path_of(config["storage"]["directory"])


@pytest.fixture(scope="module")
def manifest(directory):
    return load_tensor(directory / "manifest.pt")


def test_feature_integrity(features):
    for key in ("image_embeddings", "query_embeddings"):
        for block in features[key].split(4096):
            torch.testing.assert_close(block.norm(dim=1), torch.ones(len(block)), atol=1e-5, rtol=0)
    mapping = features["caption_to_image"]
    assert len(mapping) == len(features["query_embeddings"]) == len(features["captions"])
    assert 0 <= mapping.min() <= mapping.max() < len(features["image_embeddings"])
    for key in ("image_ids", "caption_ids"):
        assert len(set(features[key].tolist())) == len(features[key])


def test_serialization_and_partitions(config, directory, manifest):
    packed = load_tensor(directory / "weights.pt") if config["storage"]["consolidate"] else None
    ids, val = manifest["associated_image_ids"], manifest["validation_mask"]
    assert not set(ids[val].tolist()).intersection(ids[~val].tolist())
    assert len(set(manifest["query_ids"].tolist())) == len(val)
    count = 0
    sums = torch.zeros_like(manifest["reference_weights"], dtype=torch.float64)
    squares = torch.zeros_like(sums)
    for entry in manifest["shards"]:
        data = load_tensor(directory / entry["path"])
        section = slice(entry["start"], entry["stop"])
        assert torch.equal(manifest["query_ids"][section], data["query_ids"])
        assert torch.equal(manifest["teacher_valid_mask"][section], data["teacher_valid_mask"])
        w = data["weights"]
        assert torch.equal(data["weight_residuals"], w - manifest["reference_weights"])
        if packed:
            for k in ("weights", "weight_residuals", "query_embeddings", "evaluation_negative_ids"):
                assert torch.equal(data[k], packed[k][section])
        for pos, holdout, primary in zip(
            data["positive_image_ids"], data["evaluation_negative_ids"], ids[section]
        ):
            assert int(primary) in pos
            assert len(holdout.unique()) == len(holdout)
            assert not set(pos).intersection(holdout.tolist())
        train = w[(~val[section, None]) & data["teacher_valid_mask"]].double()
        count += len(train)
        sums += train.sum(0)
        squares += train.square().sum(0)
    stats = manifest["normalization"]
    mean = sums / count
    trainable = manifest["teacher_valid_mask"] & ~manifest["validation_mask"][:, None]
    assert count == int(trainable.sum()) == stats["count"]
    torch.testing.assert_close(stats["weights_mean"], mean.float())
    torch.testing.assert_close(
        stats["weight_residuals_mean"], (mean - manifest["reference_weights"]).float()
    )
    torch.testing.assert_close(
        stats["std"],
        (squares / count - mean.square()).clamp_min(0).sqrt().float(),
        atol=1e-7,
        rtol=1e-5,
    )


def test_sampling_and_independent_adam(config, manifest, features):
    cfg = deepcopy(config)
    cfg["teacher"].update(optimization_steps=5, initialization_noise_std=0.0)
    cfg["sampling"]["resample_each_epoch"] = True
    t, sampling = cfg["teacher"], cfg["sampling"]
    images = features["image_embeddings"]
    query = manifest["query_embeddings"][:1].double()
    image_to_row = {v: i for i, v in enumerate(features["image_ids"].tolist())}
    positives = [image_to_row[v] for v in manifest["positive_image_ids"][0]]
    similarities = (images @ query[0].float()).numpy()
    pool = candidate_pools(
        similarities,
        positives,
        sampling,
        cfg["evaluation"]["num_negatives"],
        np.random.default_rng(42),
    )
    sets = [set(arr) for arr in (pool.positives, pool.evaluation, pool.hard, pool.random)]
    assert sum(map(len, sets)) == len(set.union(*sets)) == len(images)
    if len(pool.hard) and len(pool.random):
        assert similarities[pool.hard].min() >= similarities[pool.random].max()
    keys = [(int(manifest["query_ids"][0]), j) for j in range(2)]
    ref, spec = manifest["reference_weights"].double(), manifest["parameter_spec"]
    model = RetrievalMLP(images.shape[-1], t["hidden_dims"]).double()
    # Float64 isolates optimizer independence from cancellation in the additive output bias.
    images = images.double()
    trained = train_teachers(
        model,
        spec,
        ref,
        images,
        query.expand(2, -1),
        [pool] * 2,
        keys,
        cfg,
        probe_indices=torch.arange(min(len(images), 16)),
    )
    actual, mask = trained.weights[0], trained.valid[0]
    assert mask.all()
    for j, key in enumerate(keys):
        model.load_state_dict(unflatten(ref, spec))
        opt = torch.optim.Adam(model.parameters(), lr=t["learning_rate"])
        rng = teacher_rng(cfg["training"]["seed"], *key)
        for _ in range(t["optimization_steps"]):
            indices, npos = step_candidates(pool, sampling, rng)
            assert len(set(indices)) == len(indices)
            assert not set(indices[npos:]).intersection(sets[0] | sets[1])
            x = images[indices]
            logits = (x @ query[0] + t["alpha"] * model(x)) / t["temperature"]
            rank_loss = logits.logsumexp(0) - logits[:npos].logsumexp(0)
            vector = flatten(dict(model.named_parameters()), spec)
            loss = rank_loss + t["initialization_regularization"] * (vector - ref).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        expected = flatten(dict(model.named_parameters()), spec)
        torch.testing.assert_close(actual[j], expected, atol=1e-8, rtol=1e-7)


def test_scalar_replay(config, directory, manifest, features):
    model = RetrievalMLP(features["image_embeddings"].shape[-1], config["teacher"]["hidden_dims"])
    alpha = config["teacher"]["alpha"]
    lookup = {id_: i for i, id_ in enumerate(features["image_ids"].tolist())}
    probes = features["image_embeddings"][[lookup[v] for v in manifest["probe_image_ids"].tolist()]]
    with torch.no_grad():
        for entry in manifest["shards"]:
            data = load_tensor(directory / entry["path"])
            # Replay one real query per shard, for every replica.
            q = data["query_embeddings"][0]
            pos = data["positive_image_ids"][0]
            ids = pos + data["evaluation_negative_ids"][0].tolist()
            x = features["image_embeddings"][[lookup[v] for v in ids]]
            base = x @ q

            def rank(scores):
                return 1 + (scores[len(pos) :] >= scores[: len(pos)].max()).sum()

            for j, w in enumerate(data["weights"][0]):
                model.load_state_dict(unflatten(w, manifest["parameter_spec"]))
                assert torch.equal(
                    flatten(dict(model.named_parameters()), manifest["parameter_spec"]), w
                )
                if data["teacher_valid_mask"][0, j]:
                    diag = data["diagnostics"]
                    torch.testing.assert_close(
                        model(probes), diag["probe_function"][0, j], rtol=1e-4, atol=2e-5
                    )
                    assert rank(base) == diag["clip_rank"][0, j]
                    scores = base + alpha * model(x)
                    assert rank(scores) == diag["teacher_rank"][0, j]
                    logits = scores / config["teacher"]["temperature"]
                    loss = logits.logsumexp(0) - logits[: len(pos)].logsumexp(0)
                    torch.testing.assert_close(loss, diag["eval_loss"][0, j], atol=2e-5, rtol=1e-4)


def test_multi_positive_loss_on_repeated_coco_caption(config, features):
    from weightflow.teachers.build import query_positives
    from weightflow.teachers.losses import ranking_loss
    from weightflow.teachers.sampling import pack_candidates

    # Find a text that COCO annotates on two distinct images.
    seen = {}
    mapping = features["caption_to_image"].tolist()
    for i, caption in enumerate(features["captions"]):
        earlier = seen.setdefault(caption, i)
        if mapping[earlier] != mapping[i]:
            break
    else:
        raise AssertionError("Expected a repeated caption in COCO training annotations")
    query_id = features["caption_ids"][earlier].item()
    other_image = features["image_ids"][mapping[i]].item()
    pos = query_positives(features, [earlier], {str(query_id): [other_image]})[0]
    assert set(pos) == {mapping[earlier], mapping[i]}
    neg = next(n for n in range(len(mapping)) if n not in pos)
    rows = [(np.append(pos, neg), 2), (np.array([mapping[earlier], neg]), 1)]
    ids, positives, valid = pack_candidates(rows)
    scores = features["image_embeddings"][ids] @ features["query_embeddings"][earlier]
    temp = config["teacher"]["temperature"]
    actual = ranking_loss(scores, torch.from_numpy(positives), torch.from_numpy(valid), temp)
    for j, (indices, npositive) in enumerate(rows):
        probabilities = (scores[j, : len(indices)] / temp).softmax(0)
        torch.testing.assert_close(actual[j], -probabilities[:npositive].sum().log())
