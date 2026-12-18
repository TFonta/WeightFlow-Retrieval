"""Replay paired statistics from the saved COCO experiments, without inference."""

import numpy as np
import pandas as pd

from Retrieval.evaluation.comparison import bootstrap_intervals, paired_intervals, recall_hits
from Weights_Generation.common import resolve


def test_original_bootstrap_matches_saved_results():
    folder = resolve("Retrieval/outputs/experiment/test")
    with np.load(folder / "ranks.npz") as ranks:
        new = np.stack([ranks[f"exhaustive_B7_{seed}"] for seed in (42, 43, 44)])
        old = np.stack([ranks[f"exhaustive_B1_{seed}"] for seed in (42, 43, 44)])
        positives = ranks["positives"]
    delta = 100 * (recall_hits(new) - recall_hits(old)).mean(0)
    low, high = bootstrap_intervals(
        delta[None], positives, int(positives.max()) + 1, np.random.default_rng(1329)
    )[:, 0]
    saved = pd.read_csv(folder / "paired.csv").iloc[0]
    assert (saved.method, saved.comparator) == ("B7", "B1")
    np.testing.assert_allclose(
        [delta.mean(), low, high],
        saved[["delta_mean_recall_pp", "ci_low", "ci_high"]].to_numpy(dtype=float),
        rtol=0,
        atol=1e-12,
    )


def test_semantic_bootstrap_matches_saved_results():
    folder = resolve("Retrieval/outputs/semantic_full/comparison")
    ranks = {}
    seeds = (42, 43, 44)
    for seed in seeds:
        with np.load(folder / f"test_{seed}.npz") as data:
            for name in ("semantic_B3", "original_B3"):
                ranks[name, seed] = data[name]
    with np.load(resolve("Retrieval/outputs/experiment/test/ranks.npz")) as data:
        positives = data["positives"]
    rows = paired_intervals(ranks, positives, 5000, [("semantic_B3", "original_B3")], seeds)
    saved = (
        pd.read_csv(folder / "paired_comparisons.csv")
        .query("split == 'test' and subset == 'all' and method == 'semantic_B3'")
        .set_index("metric")
    )
    for row in rows:
        expected = saved.loc[row["metric"]]
        assert row["queries"] == expected.queries
        assert row["image_clusters"] == expected.image_clusters
        for field in ("delta", "ci_low", "ci_high"):
            np.testing.assert_allclose(row[field], expected[field], rtol=0, atol=1e-12)
