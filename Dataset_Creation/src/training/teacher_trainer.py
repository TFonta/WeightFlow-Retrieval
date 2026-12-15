from time import perf_counter

import numpy as np
import torch

from src.data.sampling import pack_candidates, step_candidates
from src.models.parameter_spec import batched_forward
from src.training.losses import ranking_loss


def teacher_rng(seed, caption_id, replica):
    return np.random.default_rng([seed, int(caption_id), replica, 71])


def tensor_candidates(rows, device):
    return tuple(torch.from_numpy(x).to(device) for x in pack_candidates(rows))


def best_rank(scores, pos, valid):
    # Conservative tie handling against negatives, including at the cutoff.
    best = scores.masked_fill(~pos, -torch.inf).amax(-1, keepdim=True)
    return 1 + ((scores >= best) & valid & ~pos).sum(-1)


def train_batch(model, spec, reference, images, queries, pools, keys, probe_indices, config):
    teacher, sampling = config["teacher"], config["sampling"]
    device = images.device
    rngs = [teacher_rng(config["training"]["seed"], *key) for key in keys]
    initial = reference.repeat(len(keys), 1)
    if teacher["initialization_noise_std"]:
        noise = np.stack([r.standard_normal(reference.numel(), dtype=np.float32) for r in rngs])
        initial += torch.from_numpy(noise).to(device) * teacher["initialization_noise_std"]
    weights = torch.nn.Parameter(initial)
    optimizer = torch.optim.Adam([weights], lr=teacher["learning_rate"])
    history = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for step in range(teacher["optimization_steps"]):
        if step == 0 or sampling["resample_each_epoch"]:
            rows = [step_candidates(pool, sampling, r) for pool, r in zip(pools, rngs)]
            ids, pos, valid = tensor_candidates(rows, device)
            x = images[ids]
            base = torch.bmm(x, queries.unsqueeze(2)).squeeze(2)
        scores = base + teacher["alpha"] * batched_forward(model, spec, weights, x)
        loss = ranking_loss(scores, pos, valid, teacher["temperature"])
        loss = loss + teacher["initialization_regularization"] * (weights - reference).square().mean(-1)
        optimizer.zero_grad(set_to_none=True)
        loss.sum().backward()  # Each row receives its own unscaled gradient.
        optimizer.step()
        history.append(loss.detach())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    with torch.no_grad():
        rows = [(np.concatenate((p.positives, p.evaluation)), len(p.positives)) for p in pools]
        ids, pos, valid = tensor_candidates(rows, device)
        x = images[ids]
        clip = torch.bmm(x, queries.unsqueeze(2)).squeeze(2)
        scores = clip + teacher["alpha"] * batched_forward(model, spec, weights, x)
        probes = images[probe_indices].expand(len(keys), -1, -1)
        functions = batched_forward(model, spec, weights, probes)
        curves = torch.stack(history, dim=1)
        loss = ranking_loss(scores, pos, valid, teacher["temperature"])
        mask = (weights.isfinite().all(-1) & curves.isfinite().all(-1) & loss.isfinite()
                & functions.isfinite().all(-1))
        diagnostics = dict(train_curve=curves, eval_loss=loss,
                           clip_eval_loss=ranking_loss(clip, pos, valid, teacher["temperature"]),
                           clip_rank=best_rank(clip, pos, valid), teacher_rank=best_rank(scores, pos, valid),
                           parameter_norm=weights.norm(dim=-1), residual_norm=(weights-reference).norm(dim=-1),
                           probe_function=functions, probe_clip=(probes @ queries.unsqueeze(2)).squeeze(2))
    return (weights.detach().cpu(), mask.cpu(), {k: v.cpu() for k, v in diagnostics.items()},
            dict(teachers=len(keys), optimization_seconds=seconds, peak_cuda_bytes=peak))
