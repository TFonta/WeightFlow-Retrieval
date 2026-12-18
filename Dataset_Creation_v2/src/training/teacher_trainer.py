"""Batched semantic teachers and matched single-positive controls."""

import numpy as np
import torch
from Weights_Generation.common import batched_forward
from src.data.sampling import step_candidates
from src.training.teacher_trainer import teacher_rng, tensor_candidates
from src.training.losses import weighted_loss


def train_pair(model, spec, ref, z, queries, pools, confidence, keys, cfg, include_control=True):
    """Fit [semantic, control] arms using the same initialization and negative draws.

    Rows within each arm are independent teachers. The optional control arm
    removes pseudo-positives from its loss instead of treating them as negatives.
    Return weights [arms, teachers, P] and losses [initial/final, arms, teachers].
    """
    teacher, sampling = cfg["teacher"], cfg["sampling"]
    teacher_count = len(keys)
    num_arms = 2 if include_control else 1
    rngs = [teacher_rng(cfg["training"]["seed"], *key) for key in keys]
    initial = ref.repeat(teacher_count, 1)
    if teacher["initialization_noise_std"]:
        noise = np.stack([r.standard_normal(ref.numel(), dtype=np.float32) for r in rngs])
        initial += torch.from_numpy(noise).to(ref) * teacher["initialization_noise_std"]
    weights = torch.nn.Parameter(initial.repeat(num_arms, 1))
    optimizer = torch.optim.Adam([weights], lr=teacher["learning_rate"])
    candidate_count = (
        max(map(len, confidence))
        + sampling["num_random_negatives"]
        + sampling["num_hard_negatives"]
    )
    targets = torch.zeros(num_arms * teacher_count, candidate_count, device=z.device)
    for teacher_index, positive_weights in enumerate(confidence):
        targets[teacher_index, : len(positive_weights)] = torch.as_tensor(
            positive_weights, device=z.device
        )
    if include_control:
        targets[teacher_count:, 0] = 1.0
    for step in range(teacher["optimization_steps"]):
        if step == 0 or sampling["resample_each_epoch"]:
            rows = [step_candidates(p, sampling, r) for p, r in zip(pools, rngs)]
            candidate_indices, positive_mask, candidate_mask = tensor_candidates(rows, z.device)
            candidate_images = z[candidate_indices]
            clip_scores = torch.bmm(candidate_images, queries.unsqueeze(-1)).squeeze(-1)
            if include_control:
                control_mask = candidate_mask & (~positive_mask | (targets[teacher_count:] > 0))
                training_mask = torch.cat((candidate_mask, control_mask))
            else:
                training_mask = candidate_mask
        # Separate forward passes reuse the image block and save duplicating its storage.
        outputs = [
            clip_scores
            + teacher["alpha"] * batched_forward(model, spec, arm_weights, candidate_images)
            for arm_weights in weights.split(teacher_count)
        ]
        losses = weighted_loss(torch.cat(outputs), training_mask, targets, teacher["temperature"])
        losses += teacher["initialization_regularization"] * (weights - ref).square().mean(-1)
        if step == 0:
            initial_loss = losses.detach()
        optimizer.zero_grad(set_to_none=True)
        # Sum independent row losses; averaging would scale gradients with batch size.
        losses.sum().backward()
        optimizer.step()
    if not torch.isfinite(weights).all() or not torch.isfinite(losses).all():
        raise FloatingPointError("Nonfinite teacher parameters or final loss")
    return weights.detach().cpu().reshape(num_arms, teacher_count, -1), torch.stack(
        (initial_loss, losses.detach())
    ).cpu().reshape(2, num_arms, teacher_count)
