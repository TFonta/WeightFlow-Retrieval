import numpy as np
import torch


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
