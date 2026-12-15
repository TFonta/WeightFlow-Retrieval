"""Numerical and integration checks on actual COCO captions and fitted Stage A MLPs."""

from copy import deepcopy

import pytest
import torch

from Weights_Generation import train as training
from Weights_Generation.common import (
    flatten,
    load_tensor,
    read_config,
    resolve,
    retrieval_model,
    unflatten,
)
from Weights_Generation.data.weight_dataset import TeacherCorpus
from Weights_Generation.flow_matching.objectives import loss
from Weights_Generation.flow_matching.solvers import integrate
from Weights_Generation.models.generator import WeightFlow
from Weights_Generation.preprocessing.normalization import fit, inverse, normalize
from Weights_Generation.preprocessing.pca import fit_pca
from Weights_Generation.preprocessing.weight_alignment import align


@pytest.fixture(scope="module")
def corpus():
    torch.set_num_threads(2)
    cfg = read_config(resolve("Weights_Generation/configs/deepweightflow.yaml"))
    cfg["data"]["weights_path"] = "Dataset_Creation/outputs/stage_a/weights.pt"
    return TeacherCorpus(cfg)


@pytest.mark.parametrize(
    "residual,mode", [(True, "global"), (True, "per_layer"), (False, "per_parameter")]
)
def test_training_only_moments_and_inverse(corpus, residual, mode):
    config = dict(corpus.config["data"], use_residual_weights=residual, normalization=mode)
    state = fit(corpus, config)
    all_w = corpus.header["weights"]
    w = all_w[corpus.mask & ~corpus.validation[:, None]].double()
    if residual:
        w -= corpus.reference
    if mode == "global":
        expected = w.mean()
        std = w.std(correction=0)
        torch.testing.assert_close(state["mean"], expected.float().expand_as(state["mean"]))
        torch.testing.assert_close(state["scale"], std.float().expand_as(state["scale"]))
    elif mode == "per_layer":
        for key in ["net.0", "net.2", "net.4"]:
            ids = torch.cat(
                [
                    torch.arange(p["offset"], p["offset"] + p["size"])
                    for p in corpus.spec
                    if p["name"].rsplit(".", 1)[0] == key
                ]
            )
            torch.testing.assert_close(
                state["mean"][ids], w[:, ids].mean().float().expand(len(ids))
            )
            torch.testing.assert_close(
                state["scale"][ids], w[:, ids].std(correction=0).float().expand(len(ids))
            )
    else:
        torch.testing.assert_close(state["mean"], w.mean(0).float())
        torch.testing.assert_close(
            state["scale"],
            w.std(0, correction=0).clamp_min(config["normalization_epsilon"]).float(),
        )
    _, v = corpus.samples(True, 8, 7)
    torch.testing.assert_close(inverse(normalize(v, state), state), v)


def test_pca_and_reconstruction(corpus):
    norm = fit(corpus, corpus.config["data"])
    pc = fit_pca(
        corpus,
        norm,
        dict(n_components=16, oversampling=4, explained_variance_threshold=0.01),
        torch.device("cpu"),
        42,
    )
    model = WeightFlow(corpus.config, corpus.query.shape[1], dict(**norm, **pc))
    train = corpus.header["weights"][corpus.mask & ~corpus.validation[:, None]]
    errors = [
        ((model.decode(model.encode(w)) - w) / model.scale).square().sum() for w in train.split(64)
    ]
    torch.testing.assert_close(
        sum(errors) / train.numel(), model.train_pca_mse, atol=2e-5, rtol=5e-5
    )
    assert model.explained_ratio.sum() >= 0.01
    rows, v = corpus.samples(True, 4, 42)
    w = model.generate(corpus.query[rows], 2, 4, "euler", seed=3)
    assert w.shape == (len(v), 2, len(corpus.reference))


def test_alignment_preserves_real_teacher_outputs(corpus, tmp_path):
    cfg = deepcopy(corpus.config)
    cfg["alignment"].update(enabled=True, cache=str(tmp_path))
    aligned = TeacherCorpus(cfg)
    weights = aligned.shard(0)
    (cache_file,) = aligned.cache.glob("*.pt")
    timestamp = cache_file.stat().st_mtime_ns
    torch.testing.assert_close(weights, aligned.shard(0))
    assert cache_file.stat().st_mtime_ns == timestamp
    v = corpus.shard(0)[0, 0]
    params = unflatten(v, corpus.spec)
    perm = torch.arange(params["net.0.bias"].numel()).flip(0)
    params["net.0.weight"] = params["net.0.weight"][perm]
    params["net.0.bias"] = params["net.0.bias"][perm]
    params["net.2.weight"] = params["net.2.weight"][:, perm]
    result = align(flatten(params, corpus.spec), v, corpus.spec, 30)
    torch.testing.assert_close(result, v)
    net = retrieval_model(corpus.spec)
    net.load_state_dict(unflatten(result, corpus.spec))
    before = net(aligned.probes)
    net.load_state_dict(unflatten(v, corpus.spec))
    torch.testing.assert_close(before, net(aligned.probes))


def test_paired_loading_conditioning_and_gradient(corpus):
    # Confirm actual query-to-replica associations after shard/block shuffling.
    qids = {vec.numpy().tobytes(): [] for vec in corpus.query}
    for i, vec in enumerate(corpus.query):
        qids[vec.numpy().tobytes()].append(i)
    w, q = next(corpus.batches(False, 12, 17, 3))
    residual, other_q = next(corpus.batches(False, 12, 17, 3, residual=True))
    torch.testing.assert_close(other_q, q, rtol=0, atol=0)
    torch.testing.assert_close(residual, w - corpus.reference, rtol=0, atol=0)
    for wi, qi in zip(w, q):
        rows = qids[qi.numpy().tobytes()]
        assert any(
            corpus.eligible[i]
            and not corpus.validation[i]
            and (corpus.header["weights"][i] == wi).all(1).any()
            for i in rows
        )
    state = fit(corpus, corpus.config["data"])
    for architecture in ("residual_mlp", "deepweightflow_mlp"):
        cfg = deepcopy(corpus.config)
        cfg["model"].update(architecture=architecture, hidden_dim=48, dropout=0.0)
        model = WeightFlow(cfg, q.shape[1], state)
        opt = torch.optim.AdamW(model.parameters())
        rng = torch.Generator().manual_seed(7)
        for _ in range(2):
            opt.zero_grad()
            objective = loss(model.field, model.encode(w), q, cfg["flow_matching"], rng)
            objective.backward()
            opt.step()
        assert model.field.condition.text[0].weight.grad.norm() > 0
        correct = model.generate(q, 2, 4, seed=5)
        shifted = model.generate(q.roll(1, 0), 2, 4, seed=5)
        assert not torch.equal(correct, shifted)
        torch.testing.assert_close(correct, model.generate(q, 2, 4, seed=5))
        assert not torch.equal(correct[:, 0], correct[:, 1])


def test_ode_against_closed_form_on_real_weights(corpus):
    rows, w = corpus.samples(True, 4, 15)
    q = corpus.query[rows].double()
    w = w.double()

    # Test the integration rule using a solvable velocity on these real starting vectors.
    def field(x, t, condition):
        return x * (t + condition.norm(dim=1, keepdim=True))

    exact = w * (q.norm(dim=1, keepdim=True) + 0.5).exp()
    rk, trajectory = integrate(field, w, q, 32, "rk4", True)
    torch.testing.assert_close(rk, exact, rtol=3e-7, atol=1e-8)
    torch.testing.assert_close(trajectory[0], w)
    torch.testing.assert_close(trajectory[-1], rk)
    euler = integrate(field, w, q, 32, "euler")
    assert (rk - exact).norm() < (euler - exact).norm()
    torch.testing.assert_close(integrate(field, w, q, 1, "euler"), w + field(w, 0, q))


def test_epoch_resume_reproduces_ema(corpus, tmp_path, monkeypatch):
    cfg = deepcopy(corpus.config)
    cfg["model"]["hidden_dim"] = 32
    cfg["training"].update(
        epochs=2, device="cpu", mixed_precision="fp32", batch_size=128, gradient_accumulation=3
    )
    cfg["training"]["output"] = str(tmp_path / "control")
    monkeypatch.setattr(training, "TeacherCorpus", lambda cfg: corpus)
    training.train(cfg)
    expected = load_tensor(tmp_path / "control/latest.pt")
    cfg["training"]["output"] = str(tmp_path / "resume")
    save = training.save_tensor

    def interrupt_after_checkpoint(obj, path):
        save(obj, path)
        if path.name == "latest.pt":
            raise InterruptedError

    with monkeypatch.context() as m:
        m.setattr(training, "save_tensor", interrupt_after_checkpoint)
        with pytest.raises(InterruptedError):
            training.train(cfg)
    training.train(cfg, tmp_path / "resume/latest.pt")
    resumed = load_tensor(tmp_path / "resume/latest.pt")
    for key in ("field", "ema"):
        for name, value in expected[key].items():
            torch.testing.assert_close(resumed[key][name], value, rtol=0, atol=0)


def test_official_splits_and_image_groups(corpus):
    import json

    with resolve(corpus.header["metadata"]["config"]["dataset"]["annotations"]).open() as stream:
        images = json.load(stream)["images"]
    official_val = {r["cocoid"] for r in images if "val2014" in r["filename"]}
    with resolve(corpus.config["data"]["official_val2017_annotations"]).open() as stream:
        official_val.update(r["id"] for r in json.load(stream)["images"])
    ids = corpus.header["associated_image_ids"]
    train = set(ids[corpus.mask.any(1) & ~corpus.validation].tolist())
    val = set(ids[corpus.mask.any(1) & corpus.validation].tolist())
    assert train and val and train.isdisjoint(val)
    assert (train | val).isdisjoint(official_val)
    assert set(ids[~corpus.eligible].tolist()) <= official_val
