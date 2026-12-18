"""Run fingerprints, config handling, bootstrap protocol and atomic writers."""

import copy
import json
import os

import numpy as np
import pytest

from weightflow.io import read_config, resolve, save_json, write_csv
from weightflow.retrieval.experiment import (
    bootstrap_nonempty,
    content_signature,
    current_signature,
    signature,
    signature_ok,
)
from weightflow.retrieval.metrics import bootstrap_intervals, paired_intervals
from weightflow.retrieval.retriever import Retriever


@pytest.fixture
def fake(tmp_path):
    """A config over tiny stand-in artifacts (alpha is set, so nothing is loaded)."""
    files = {}
    for name in ("stage.pt", "a.pt", "b.pt"):
        files[name] = tmp_path / name
        files[name].write_bytes(name.encode() * 10)
    return dict(
        data=dict(stage_a=str(files["stage.pt"])),
        generator=dict(checkpoint=str(files["a.pt"])),
        sweeps=dict(checkpoints=[str(files["a.pt"]), str(files["b.pt"])]),
        retrieval=dict(alpha=0.1),
        evaluation=dict(),
    ), files


def test_touching_artifacts_keeps_content_signature(fake):
    cfg, files = fake
    legacy, content = signature(cfg), content_signature(cfg)
    stat = files["a.pt"].stat()
    os.utime(files["a.pt"], ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    assert signature(cfg) != legacy and content_signature(cfg) == content
    assert signature_ok(content, cfg) and not signature_ok(legacy, cfg)
    files["b.pt"].write_bytes(b"different")
    assert content_signature(cfg) != content
    assert current_signature(cfg) == content_signature(cfg)


def test_saved_selection_signatures_are_accepted():
    """Existing experiment outputs keep validating (legacy mtime fingerprints)."""
    cfg = read_config(resolve("Retrieval/configs/retrieval.yaml"))
    stored = json.loads(resolve("Retrieval/outputs/experiment/selection.json").read_text())
    assert signature_ok(stored["signature"], cfg)
    cfg["retrieval"]["aggregation"] = "max"
    assert not signature_ok(stored["signature"], cfg)


def test_retriever_does_not_mutate_the_config():
    cfg = read_config(resolve("Retrieval/configs/retrieval.yaml"))
    cfg["execution"]["device"] = "cpu"
    assert cfg["retrieval"]["alpha"] is None
    before, fingerprint = copy.deepcopy(cfg), signature(cfg)
    retriever = Retriever(cfg)
    assert cfg == before and signature(cfg) == fingerprint
    assert retriever.alpha == retriever.original_alpha


def test_nonempty_bootstrap_is_opt_in():
    rng = np.random.default_rng(0)
    positives = np.repeat(np.arange(40), 3)
    ranks = {(m, 0): rng.integers(1, 30, len(positives)) for m in ("new", "old")}
    kwargs = dict(comparisons=[("new", "old")], seeds=[0], n_boot=200)
    full = paired_intervals(ranks, positives, 40, **kwargs)
    assert full == paired_intervals(ranks, positives, 40, nonempty=True, **kwargs)
    mask = np.arange(len(positives)) % 3 == 0  # keeps one caption of every second image
    mask &= (positives % 2 == 0)
    legacy = paired_intervals(ranks, positives, 40, mask=mask, **kwargs)
    fixed = paired_intervals(ranks, positives, 40, mask=mask, nonempty=True, **kwargs)
    assert legacy != fixed
    assert all(row["image_clusters"] == 20 for row in fixed)
    deltas = rng.normal(size=(1, len(positives)))
    assert bootstrap_intervals(deltas, positives, 40, np.random.default_rng(1)).shape == (2, 1)


def test_bootstrap_mode_is_validated():
    assert not bootstrap_nonempty(dict(evaluation={}))
    assert bootstrap_nonempty(dict(evaluation=dict(bootstrap="nonempty")))
    with pytest.raises(ValueError):
        bootstrap_nonempty(dict(evaluation=dict(bootstrap="all")))


def test_atomic_writers_do_not_share_temporary_names(tmp_path):
    save_json(dict(x=1), tmp_path / "x.json")
    write_csv([dict(a=1)], tmp_path / "x.csv")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.csv", "x.json"]
    with pytest.raises(ValueError):
        save_json(dict(x=float("nan")), tmp_path / "x.json")
    assert json.loads((tmp_path / "x.json").read_text()) == dict(x=1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.csv", "x.json"]
