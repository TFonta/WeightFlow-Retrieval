import torch

__all__ = ["ranking_loss", "weighted_loss"]


def weighted_loss(scores, valid, confidence, temperature):
    """Semantic cross-entropy with normalized confidence on each positive.

    Unlike the ranking loss, this rewards probability assigned to every
    positive. Mask zero-confidence entries before multiplying to avoid 0 * -inf
    at padded candidates.
    """
    logits = (scores / temperature).masked_fill(~valid, -torch.inf)
    log_prob = logits.log_softmax(-1)
    return -(confidence * log_prob.masked_fill(confidence == 0, 0)).sum(-1)


def ranking_loss(scores, positive, valid, temperature):
    logits = scores / temperature
    return torch.logsumexp(logits.masked_fill(~valid, -torch.inf), dim=-1) - torch.logsumexp(
        logits.masked_fill(~positive, -torch.inf), dim=-1
    )
