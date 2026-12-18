"""Numerical checks on held-out COCO features and actual Stage B checkpoints."""

import json
import numpy as np
import pytest
import torch
from scipy.stats import spearmanr
from Retrieval.data import cache_split
from Retrieval.evaluation.diversity import diversity
from Retrieval.evaluation.experiment import shuffle_queries
from Retrieval.evaluation.metrics import metrics, positive_rank
from Retrieval.models.generated_retriever import Retriever, initial_noise
from Retrieval.utils.aggregation import ScoreAccumulator
from Retrieval.utils.indexing import GalleryIndex
from Retrieval.utils.scoring import cosine, mlp_scores, score_gallery
from Weights_Generation.common import read_config, resolve, load_tensor, retrieval_model, unflatten


@pytest.fixture(scope="module")
def cfg():
    torch.set_num_threads(3)
    c = read_config(resolve("Retrieval/configs/retrieval.yaml"))
    c["execution"]["device"] = "cpu"
    return c


@pytest.fixture(scope="module")
def data(cfg):
    return cache_split(cfg, "val")


@pytest.fixture(scope="module")
def engine(cfg):
    return Retriever(cfg)


@pytest.fixture(scope="module")
def inputs(engine, data):
    q = data["queries"][:3]
    ids = data["query_ids"][:3]
    w = engine.generate(q, ids, 42, 3, 5, "euler")
    return q, ids, w, data["images"][:73]


def test_checkpoint_inversion_and_scalar_reconstruction(cfg, data):
    for path in cfg["sweeps"]["checkpoints"]:
        rt = Retriever(cfg, path)
        c = load_tensor(resolve(path))
        q = data["queries"][:2]
        ids = data["query_ids"][:2]
        noise = initial_noise(ids, 2, rt.model.dim, 43, rt.std, rt.device)
        w, trajectory = rt.model.generate(q, 2, 3, "rk4", initial_noise=noise, trajectory=True)
        s = c["preprocessing"]
        final = trajectory[-1]
        if "components" in s:
            final = final @ s["components"].T + s["pca_mean"]
        ref = (final * s["scale"] + s["mean"] + s["origin"]).reshape_as(w)
        torch.testing.assert_close(w, ref, rtol=0, atol=0)
        z = data["images"][:12]
        scalar = retrieval_model(rt.spec)
        predictions = mlp_scores(w, z, rt.spec)
        for i in range(len(q)):
            for j in range(2):
                scalar.load_state_dict(unflatten(w[i, j], rt.spec), strict=True)
                torch.testing.assert_close(predictions[i, j], scalar(z), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("aggregation", ["mean", "max", "logsumexp", "uncertainty"])
def test_chunked_aggregation(engine, inputs, aggregation):
    q, _, w, z = inputs
    s = dict(engine.cfg["retrieval"], alpha=0.1, aggregation=aggregation)
    e = dict(engine.cfg["execution"], image_chunk_size=7, network_chunk_size=2)
    raw = mlp_scores(w, z, engine.spec)
    single = q @ z.T
    all_scores = single[:, None, :] + 0.1 * raw
    if aggregation == "mean":
        expected = all_scores.mean(1)
    elif aggregation == "max":
        expected = all_scores.amax(1)
    elif aggregation == "logsumexp":
        t = s["aggregation_temperature"]
        expected = t * (torch.logsumexp(all_scores / t, 1) - np.log(w.shape[1]))
    else:
        expected = all_scores.mean(1) - s["uncertainty_beta"] * all_scores.std(1, correction=0)
    actual = score_gallery(q, z, w, engine.spec, s, e, base=single)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    idx = single.argsort(1, descending=True)[:, :17].sort(1).values
    subset = score_gallery(q, z, w, engine.spec, s, e, indices=idx, base=single.gather(1, idx))
    torch.testing.assert_close(subset, expected.gather(1, idx), rtol=1e-5, atol=1e-6)
    for mode in ("mean", "max", "logsumexp", "uncertainty"):
        a = ScoreAccumulator(mode)
        a.add(all_scores[:, :1])
        torch.testing.assert_close(a.result(), all_scores[:, 0])


def test_common_noise_shuffle_and_batch_independence(engine, inputs, data):
    q, ids, w, _ = inputs
    n = initial_noise(ids, 4, engine.model.dim, 42, engine.std, engine.device).reshape(3, 4, -1)
    two = initial_noise(ids, 2, engine.model.dim, 42, engine.std, engine.device).reshape(3, 2, -1)
    assert torch.equal(two, n[:, :2])
    single = engine.generate(q[1:2], ids[1:2], 42, 3, 5, "euler")
    torch.testing.assert_close(single, w[1:2], atol=2e-6, rtol=3e-4)
    other = shuffle_queries(data["queries"][:48], 42)
    assert not (other == data["queries"][:48]).all(1).any()
    assert engine.null_trained
    changed = engine.model.generate(q.roll(1, 0), 2, 5, "euler", initial_noise=two.reshape(6, -1))
    assert not torch.equal(changed, w[:, :2])


def test_zero_alpha_real_gallery_and_rank_metrics(engine, data):
    rows = torch.arange(40, 400, 9)
    q = data["queries"][rows]
    ids = data["query_ids"][rows]
    pos = data["positives"][rows]
    z = data["images"]
    clip = cosine(q, z, 377)
    w = engine.generate(q, ids, 42, 2, 2, "euler")
    s = dict(engine.cfg["retrieval"], alpha=0)
    e = dict(engine.cfg["execution"], image_chunk_size=377)
    actual = score_gallery(q, z, w, engine.spec, s, e, base=clip)
    assert torch.equal(actual, clip)
    order = clip.argsort(dim=1, descending=True, stable=True)
    truth = (order == pos[:, None]).long().argmax(1) + 1
    r = positive_rank(actual, pos)
    assert torch.equal(r, truth)
    res = metrics(r.numpy())
    for k in (1, 5, 10):
        assert res[f"r{k}"] == pytest.approx(
            100 * np.mean([int(p) in row[:k].tolist() for p, row in zip(pos, order)])
        )
    assert res["mrr"] == pytest.approx(np.mean(1 / truth.numpy()))
    for m in (5, 100, len(z)):
        idx = GalleryIndex(z).candidates(q, clip, m).sort(1).values
        assert torch.equal(positive_rank(clip.gather(1, idx), pos, idx, r), truth)
    idx = order[:, :10].sort(1).values
    sc = score_gallery(
        q, z, w, engine.spec, dict(s, alpha=0.1), e, indices=idx, base=clip.gather(1, idx)
    )
    rerank = idx.gather(1, sc.argsort(dim=1, descending=True, stable=True))
    full = torch.cat((rerank, order[:, 10:]), 1)
    assert torch.equal(positive_rank(sc, pos, idx, r), (full == pos[:, None]).long().argmax(1) + 1)


def test_disagreement_and_fixed_heads(engine, inputs):
    q, _, w, z = inputs
    f = mlp_scores(w, z, engine.spec)[0].numpy()
    scores = (q @ z.T)[0].numpy()[None, :] + 0.1 * f
    stats = diversity(f, scores, 10)
    pairs = [(0, 1), (0, 2), (1, 2)]
    expected = np.mean([spearmanr(scores[i], scores[j]).statistic for i, j in pairs])
    assert stats["spearman"] == pytest.approx(expected)
    assert stats["function_rms"] == pytest.approx(
        np.mean([np.mean((f[i] - f[j]) ** 2) ** 0.5 for i, j in pairs])
    )
    assert torch.equal(engine.reference, engine.stage["reference_weights"])
    assert torch.equal(engine.mean, engine.stage["normalization"]["weights_mean"])
    assert not torch.equal(engine.reference, engine.random(42))


def test_optional_exact_faiss(data):
    pytest.importorskip("faiss")
    z = data["images"]
    q = data["queries"][:20]
    clip = q @ z.T
    expected = GalleryIndex(z).candidates(q, clip, 100)
    assert torch.equal(GalleryIndex(z, "faiss").candidates(q, clip, 100), expected)


@pytest.mark.parametrize(
    "mode,backend", [("exhaustive", "torch"), ("two_stage", "torch"), ("two_stage", "faiss")]
)
def test_streamed_retrieval_matches_full_scores(engine, data, monkeypatch, mode, backend):
    if backend == "faiss":
        pytest.importorskip("faiss")
    # Keep several real image and query blocks and request part of the unreranked tail.
    q, ids, z = data["queries"][:5], data["query_ids"][:5], data["images"][:73]
    monkeypatch.setitem(
        engine.cfg,
        "execution",
        dict(
            engine.cfg["execution"], query_batch_size=3, image_chunk_size=11, network_chunk_size=4
        ),
    )
    monkeypatch.setitem(
        engine.cfg,
        "generator",
        dict(engine.cfg["generator"], num_samples=3, integration_steps=3, solver="euler"),
    )
    for alpha in (0.0, 0.05):
        monkeypatch.setitem(
            engine.cfg,
            "retrieval",
            dict(
                engine.cfg["retrieval"],
                alpha=alpha,
                mode=mode,
                index=backend,
                candidate_pool_size=19,
            ),
        )
        streamed = engine.retrieve(q, ids, z, top_k=26)
        full = engine.retrieve(q, ids, z, top_k=26, individual=True)
        # Diagnostics retain the full gallery, even when only a small pool is reranked.
        torch.testing.assert_close(torch.cat([batch["clip"] for batch in full]), cosine(q, z, 11))
        for batch, reference in zip(streamed, full, strict=True):
            assert torch.equal(batch["indices"], reference["indices"])
            torch.testing.assert_close(batch["scores"], reference["scores"], atol=1e-6, rtol=1e-5)
        if alpha == 0:
            order = cosine(q, z, 11).argsort(dim=1, descending=True, stable=True)
            assert torch.equal(torch.cat([b["indices"] for b in streamed]), order[:, :26])


def test_partition_audit(cfg):
    audit = json.loads((resolve(cfg["output"]) / "audit.json").read_text())
    assert audit["stage_b_training_teachers"] == 1490604
    for s in audit["splits"].values():
        assert s["images"] == 5000 and s["queries"] >= 25000
        assert s["stage_a_image_overlap"] == s["stage_a_caption_id_overlap"] == 0
    assert audit["val_test_image_overlap"] == audit["val_test_id_overlap"] == 0
