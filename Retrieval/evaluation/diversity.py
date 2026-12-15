import numpy as np
from scipy.stats import rankdata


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
