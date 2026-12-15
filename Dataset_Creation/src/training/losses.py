import torch


def ranking_loss(scores, positive, valid, temperature):
    logits = scores / temperature
    return (torch.logsumexp(logits.masked_fill(~valid, -torch.inf), dim=-1)
            - torch.logsumexp(logits.masked_fill(~positive, -torch.inf), dim=-1))
