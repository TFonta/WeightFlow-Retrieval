"""MLP-specific Git Re-Basin coordinate ascent, following DeepWeightFlow."""

import torch
from scipy.optimize import linear_sum_assignment

from Weights_Generation.common import flatten, unflatten


def align(vector, reference, spec, max_iterations):
    target = unflatten(reference.double(), spec)
    state = unflatten(vector.double(), spec)
    weights = [p["name"] for p in spec if p["name"].endswith(".weight")]
    for _ in range(max_iterations):
        changed = False
        for incoming, outgoing in zip(weights, weights[1:]):
            bias = incoming.removesuffix("weight") + "bias"

            # One hidden permutation acts on incoming rows, biases and outgoing columns.
            def signatures(params):
                return torch.cat((params[incoming], params[bias][:, None], params[outgoing].T), 1)

            affinity = signatures(target) @ signatures(state).T
            rows, cols = linear_sum_assignment(affinity.numpy(), maximize=True)
            if affinity[rows, cols].sum() > affinity.diag().sum() + 1e-12:
                state[incoming] = state[incoming][cols]
                state[bias] = state[bias][cols]
                state[outgoing] = state[outgoing][:, cols]
                changed = True
        if not changed:
            break
    return flatten(state, spec).to(vector.dtype)
