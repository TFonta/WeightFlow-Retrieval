"""Candidate pools: held-out evaluation negatives, hard and random training negatives."""

from dataclasses import dataclass

import numpy as np
import torch

__all__ = [
    "CandidatePools",
    "candidate_pools",
    "step_candidates",
    "pack_candidates",
    "tensor_candidates",
]


@dataclass
class CandidatePools:
    positives: np.ndarray
    evaluation: np.ndarray
    hard: np.ndarray
    random: np.ndarray


def candidate_pools(similarities, positives, sampling, evaluation_count, rng):
    """Use a shared, mixed-difficulty holdout for every replica of this query."""
    positives = np.unique(positives)
    eligible = np.ones(len(similarities), dtype=bool)
    eligible[positives] = False
    ordered = np.argsort(-similarities, kind="stable")
    ordered = ordered[eligible[ordered]]
    nh, nr = sampling["num_hard_negatives"], sampling["num_random_negatives"]
    size = sampling["hard_negative_pool_size"]
    if min(nh, nr) < 0 or nh + nr < 1 or size < nh or evaluation_count < 1:
        raise ValueError("Invalid negative sampling counts")
    if len(ordered) < evaluation_count + nh + nr:
        raise ValueError("Too few distinct training images for the requested disjoint pools")
    # Reserve some CLIP neighbors for a challenging evaluation. Uniform draws
    # then come from the remainder, including possible near neighbors.
    count = evaluation_count // 2
    near = rng.choice(ordered[: max(count, size)], count, replace=False)
    eligible[near] = False
    uniform = rng.choice(np.flatnonzero(eligible), evaluation_count - count, replace=False)
    held = np.concatenate((near, uniform))
    eligible[uniform] = False
    ordered = ordered[eligible[ordered]]
    hard = ordered[: min(size, len(ordered) - nr)] if nh else ordered[:0]
    eligible[hard] = False
    return CandidatePools(positives, held, hard, np.flatnonzero(eligible))


def step_candidates(pool, sampling, rng):
    cap = sampling["max_positives_per_step"]
    pos = pool.positives
    if cap is not None and cap < len(pos):
        pos = rng.choice(pos, cap, replace=False)
    hard = rng.choice(pool.hard, sampling["num_hard_negatives"], replace=False)
    random = rng.choice(pool.random, sampling["num_random_negatives"], replace=False)
    return np.concatenate((pos, hard, random)), len(pos)


def pack_candidates(rows):
    length = max(len(ids) for ids, _ in rows)
    ids = np.zeros((len(rows), length), dtype=np.int64)
    positive = np.zeros_like(ids, dtype=bool)
    valid = np.zeros_like(ids, dtype=bool)
    for i, (indices, npositive) in enumerate(rows):
        ids[i, : len(indices)] = indices
        positive[i, :npositive] = True
        valid[i, : len(indices)] = True
    return ids, positive, valid


def tensor_candidates(rows, device):
    return tuple(torch.from_numpy(x).to(device) for x in pack_candidates(rows))
