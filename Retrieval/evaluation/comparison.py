"""Paired retrieval statistics with captions clustered by their annotated image."""

import numpy as np


def recall_hits(ranks):
    """Per-query mean of Recall@1/5/10 indicators, as a fraction in [0, 1]."""
    return sum((ranks <= k).astype(float) for k in (1, 5, 10)) / 3


def bootstrap_intervals(deltas, positives, gallery_count, rng, *, n_boot=1000, batch_size=100):
    """Return 95% intervals for paired, seed-averaged per-query differences.

    ``deltas`` has shape [metrics, queries]. Resample whole image clusters so
    captions from the same image stay together. The explicit RNG and batch size
    preserve each experiment's historical bootstrap draws.
    """
    counts = np.bincount(positives, minlength=gallery_count)
    sums = np.stack(
        [np.bincount(positives, weights=delta, minlength=gallery_count) for delta in deltas]
    )
    estimates = []
    for start in range(0, n_boot, batch_size):
        size = min(batch_size, n_boot - start)
        draw = rng.integers(gallery_count, size=(size, gallery_count))
        estimates.append(sums[:, draw].sum(2) / counts[draw].sum(1)[None, :])
    return np.quantile(np.concatenate(estimates, axis=1), [0.025, 0.975], axis=1)


def per_query_values(ranks):
    """Metric contributions before averaging over queries or random seeds."""
    ranks = np.asarray(ranks)
    return {
        "r1": 100 * (ranks <= 1),
        "r5": 100 * (ranks <= 5),
        "r10": 100 * (ranks <= 10),
        "mean_recall": 100 * sum((ranks <= k) for k in (1, 5, 10)) / 3,
        "mrr": 1 / ranks,
        "mean_rank": ranks.astype(float),
    }


def paired_intervals(
    ranks, positives, gallery_count, comparisons, seeds, *, mask=None, subset="all", n_boot=2000
):
    """Compare named methods using saved ranks indexed by (method, seed)."""
    rng = np.random.default_rng(20261215)
    if mask is None:
        mask = np.ones(len(positives), dtype=bool)
    positives = positives[mask]
    counts = np.bincount(positives, minlength=gallery_count)
    results = []
    for new_name, old_name in comparisons:
        new = np.stack([ranks[new_name, seed][mask] for seed in seeds])
        old = np.stack([ranks[old_name, seed][mask] for seed in seeds])
        new_values, old_values = per_query_values(new), per_query_values(old)
        metric_names = list(new_values)
        deltas = np.stack([(new_values[name] - old_values[name]).mean(0) for name in metric_names])
        intervals = bootstrap_intervals(
            deltas, positives, gallery_count, rng, n_boot=n_boot, batch_size=200
        )
        for index, metric_name in enumerate(metric_names):
            low, high = intervals[:, index]
            unit = {"mean_rank": "rank_positions", "mrr": "mrr"}.get(
                metric_name, "percentage_points"
            )
            results.append(
                dict(
                    method=new_name,
                    comparator=old_name,
                    subset=subset,
                    metric=metric_name,
                    unit=unit,
                    delta=float(deltas[index].mean()),
                    ci_low=float(low),
                    ci_high=float(high),
                    queries=len(positives),
                    image_clusters=int(np.count_nonzero(counts)),
                    bootstrap_resamples=n_boot,
                )
            )
    return results
