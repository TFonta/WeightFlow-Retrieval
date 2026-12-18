"""Ranks, retrieval metrics, teacher diversity and paired image-clustered bootstrap."""

import numpy as np
import torch
from scipy.stats import rankdata

__all__ = [
    "positive_rank",
    "metrics",
    "diversity",
    "recall_hits",
    "bootstrap_intervals",
    "per_query_values",
    "paired_intervals",
]


def positive_rank(scores, positive, indices=None, clip_rank=None):
    if indices is None:
        pivot = scores.gather(1, positive[:, None])
        ids = torch.arange(scores.shape[1], device=scores.device)
        return 1 + ((scores > pivot) | ((scores == pivot) & (ids < positive[:, None]))).sum(1)
    hit = indices == positive[:, None]
    pivot = scores.gather(1, hit.long().argmax(1, keepdim=True))
    reranked = 1 + ((scores > pivot) | ((scores == pivot) & (indices < positive[:, None]))).sum(1)
    return torch.where(hit.any(1), reranked, clip_rank)


def metrics(ranks):
    ranks = np.asarray(ranks)
    if not len(ranks) or ranks.min() < 1:
        raise ValueError("Invalid retrieval ranks")
    recall = [100 * float((ranks <= k).mean()) for k in (1, 5, 10)]
    return dict(
        queries=len(ranks),
        r1=recall[0],
        r5=recall[1],
        r10=recall[2],
        mean_recall=float(np.mean(recall)),
        mrr=float((1 / ranks).mean()),
        median_rank=float(np.median(ranks)),
        mean_rank=float(ranks.mean()),
    )


def diversity(functions, scores, top_k):
    """Average over teacher pairs on each query's actual scored candidate pool."""
    k, n = scores.shape
    if k < 2:
        return None
    i, j = np.triu_indices(k, 1)
    ranks = rankdata(scores, axis=1)
    ranks -= ranks.mean(1, keepdims=True)
    lengths = np.linalg.norm(ranks, axis=1, keepdims=True)
    standardized = np.divide(ranks, lengths, out=np.zeros_like(ranks), where=lengths > 0)
    correlations = (standardized @ standardized.T)[i, j]
    good = (lengths[i, 0] > 0) & (lengths[j, 0] > 0)
    top_k = min(top_k, n)
    top = np.argsort(-scores, axis=1, kind="stable")[:, :top_k]
    indicator = np.zeros_like(scores, dtype=np.float32)
    np.put_along_axis(indicator, top, 1.0, axis=1)
    overlap = (indicator @ indicator.T)[i, j] / top_k
    # Compute in double precision for close functions.
    f = functions.astype(np.float64)
    gram = (f @ f.T) / n
    rms = np.sqrt(np.maximum(0, gram.diagonal()[i] + gram.diagonal()[j] - 2 * gram[i, j]))
    return dict(
        spearman=float(correlations[good].mean()) if good.any() else np.nan,
        top_k_overlap=float(overlap.mean()),
        function_rms=float(rms.mean()),
        score_std=float(scores.std(0).mean()),
    )


def recall_hits(ranks):
    """Per-query mean of Recall@1/5/10 indicators, as a fraction in [0, 1]."""
    return sum((ranks <= k).astype(float) for k in (1, 5, 10)) / 3


def bootstrap_intervals(
    deltas, positives, gallery_count, rng, *, n_boot=1000, batch_size=100, nonempty=False
):
    """Return 95% intervals for paired, seed-averaged per-query differences.

    ``deltas`` has shape [metrics, queries]. Resample whole image clusters so
    captions from the same image stay together. The explicit RNG and batch size
    preserve each experiment's historical bootstrap draws.

    By default (``nonempty=False``, the historical protocol) every gallery image is a
    cluster, including images with no query in this subset. ``nonempty=True`` resamples
    only clusters that have queries, which is correct for subsets such as unseen text;
    new runs select it with ``evaluation.bootstrap: nonempty``.
    """
    counts = np.bincount(positives, minlength=gallery_count)
    sums = np.stack(
        [np.bincount(positives, weights=delta, minlength=gallery_count) for delta in deltas]
    )
    if nonempty:
        keep = np.flatnonzero(counts)
        counts, sums, gallery_count = counts[keep], sums[:, keep], len(keep)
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
    ranks,
    positives,
    gallery_count,
    comparisons,
    seeds,
    *,
    mask=None,
    subset="all",
    n_boot=2000,
    nonempty=False,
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
            deltas,
            positives,
            gallery_count,
            rng,
            n_boot=n_boot,
            batch_size=200,
            nonempty=nonempty,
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
