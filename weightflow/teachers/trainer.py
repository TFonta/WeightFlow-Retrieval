"""One batched teacher loop for single-positive and semantic supervision."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from weightflow.mlp import batched_forward
from weightflow.teachers.losses import ranking_loss, weighted_loss
from weightflow.teachers.sampling import step_candidates, tensor_candidates

__all__ = ["TeacherBatch", "teacher_rng", "best_rank", "train_teachers"]


def teacher_rng(seed, caption_id, replica):
    """Make a teacher's samples independent of shard size, worker and batch order."""
    return np.random.default_rng([seed, int(caption_id), replica, 71])


def best_rank(scores, pos, valid):
    # Conservative tie handling against negatives, including at the cutoff.
    best = scores.masked_fill(~pos, -torch.inf).amax(-1, keepdim=True)
    return 1 + ((scores >= best) & valid & ~pos).sum(-1)


@dataclass
class TeacherBatch:
    """Results for ``arms`` x ``B`` teachers, on CPU.

    ``weights`` [arms, B, P]; ``valid`` [arms, B] (finite parameters, training
    curve and, when computed, diagnostics); ``curves`` [arms, B, steps] regularized
    training losses; ``diagnostics`` oracle evaluation of arm 0 or None.
    """

    weights: torch.Tensor
    valid: torch.Tensor
    curves: torch.Tensor
    diagnostics: dict | None
    resources: dict


def train_teachers(
    model,
    spec,
    reference,
    images,
    queries,
    pools,
    keys,
    config,
    *,
    confidence=None,
    control=False,
    probe_indices=None,
):
    """Optimize independent teacher rows [B, P] against cached image embeddings.

    ``keys`` holds (caption ID, replica) pairs that seed each teacher's RNG. Adam keeps
    moments per parameter element, so rows never share optimizer state, and row losses
    are summed so gradients do not scale with batch size.

    Supervision: with ``confidence=None`` the single-positive ranking loss over
    ``pool.positives``; otherwise ``confidence[i]`` weights each positive of teacher i in
    a cross-entropy (semantic). ``control=True`` (semantic only) adds a second arm with the
    same initialization and negative draws whose loss uses only the first positive and
    ignores the other pseudo-positives instead of treating them as negatives.

    With ``probe_indices``, arm 0 is also evaluated on the reserved evaluation pools
    (positives + held-out negatives) and on the probe images.
    """
    teacher, sampling = config["teacher"], config["sampling"]
    if control and confidence is None:
        raise ValueError("The matched control arm requires semantic supervision")
    device = images.device
    count = len(keys)
    arms = 2 if control else 1
    rngs = [teacher_rng(config["training"]["seed"], *key) for key in keys]
    initial = reference.repeat(count, 1)
    if teacher["initialization_noise_std"]:
        noise = np.stack([r.standard_normal(reference.numel(), dtype=np.float32) for r in rngs])
        initial += torch.from_numpy(noise).to(device) * teacher["initialization_noise_std"]
    weights = torch.nn.Parameter(initial.repeat(arms, 1))
    optimizer = torch.optim.Adam([weights], lr=teacher["learning_rate"])
    if confidence is not None:
        width = (
            max(map(len, confidence))
            + sampling["num_random_negatives"]
            + sampling["num_hard_negatives"]
        )
        targets = torch.zeros(arms * count, width, device=device)
        for row, values in enumerate(confidence):
            targets[row, : len(values)] = torch.as_tensor(values, device=device)
        if control:
            targets[count:, 0] = 1.0
    history = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for step in range(teacher["optimization_steps"]):
        if step == 0 or sampling["resample_each_epoch"]:
            rows = [step_candidates(pool, sampling, r) for pool, r in zip(pools, rngs)]
            candidate_indices, positive_mask, candidate_mask = tensor_candidates(rows, device)
            candidate_images = images[candidate_indices]
            clip_scores = torch.bmm(candidate_images, queries.unsqueeze(2)).squeeze(2)
            training_mask = candidate_mask
            if control:
                control_mask = candidate_mask & (~positive_mask | (targets[count:] > 0))
                training_mask = torch.cat((candidate_mask, control_mask))
        # One forward pass per arm reuses the image block instead of duplicating it.
        scores = torch.cat(
            [
                clip_scores
                + teacher["alpha"] * batched_forward(model, spec, arm, candidate_images)
                for arm in weights.split(count)
            ]
        )
        if confidence is None:
            losses = ranking_loss(scores, positive_mask, candidate_mask, teacher["temperature"])
        else:
            losses = weighted_loss(scores, training_mask, targets, teacher["temperature"])
        losses = losses + teacher["initialization_regularization"] * (
            weights - reference
        ).square().mean(-1)
        optimizer.zero_grad(set_to_none=True)
        losses.sum().backward()
        optimizer.step()
        history.append(losses.detach())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    peak_cuda_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    with torch.no_grad():
        curves = torch.stack(history, dim=1)
        valid = weights.isfinite().all(-1) & curves.isfinite().all(-1)
        diagnostics = None
        if probe_indices is not None:
            diagnostics = _diagnostics(
                model, spec, reference, images, queries, pools, weights[:count], probe_indices,
                teacher,
            )
            diagnostics["train_curve"] = curves[:count]
            valid[:count] &= (
                diagnostics["eval_loss"].isfinite()
                & diagnostics["probe_function"].isfinite().all(-1)
            )
            diagnostics = {k: v.cpu() for k, v in diagnostics.items()}
    return TeacherBatch(
        weights=weights.detach().cpu().reshape(arms, count, -1),
        valid=valid.cpu().reshape(arms, count),
        curves=curves.cpu().reshape(arms, count, -1),
        diagnostics=diagnostics,
        resources=dict(
            teachers=count * arms, optimization_seconds=seconds, peak_cuda_bytes=peak_cuda_bytes
        ),
    )


def _diagnostics(model, spec, reference, images, queries, pools, weights, probe_indices, teacher):
    """Oracle evaluation on reserved pools, which training never sampled."""
    rows = [(np.concatenate((p.positives, p.evaluation)), len(p.positives)) for p in pools]
    candidate_indices, positive_mask, candidate_mask = tensor_candidates(rows, images.device)
    candidate_images = images[candidate_indices]
    clip_scores = torch.bmm(candidate_images, queries.unsqueeze(2)).squeeze(2)
    scores = clip_scores + teacher["alpha"] * batched_forward(
        model, spec, weights, candidate_images
    )
    probes = images[probe_indices].expand(len(weights), -1, -1)
    temperature = teacher["temperature"]
    return dict(
        eval_loss=ranking_loss(scores, positive_mask, candidate_mask, temperature),
        clip_eval_loss=ranking_loss(clip_scores, positive_mask, candidate_mask, temperature),
        clip_rank=best_rank(clip_scores, positive_mask, candidate_mask),
        teacher_rank=best_rank(scores, positive_mask, candidate_mask),
        parameter_norm=weights.norm(dim=-1),
        residual_norm=(weights - reference).norm(dim=-1),
        probe_function=batched_forward(model, spec, weights, probes),
        probe_clip=(probes @ queries.unsqueeze(2)).squeeze(2),
    )
