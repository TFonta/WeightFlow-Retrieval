"""Weight preprocessing: Git Re-Basin alignment, normalization and randomized PCA."""

import torch
from scipy.optimize import linear_sum_assignment

from weightflow.mlp import flatten, unflatten
from weightflow.teachers.build import normalization

__all__ = ["align", "fit", "normalize", "inverse", "fit_pca"]


# ---------------------------------------------------------------- alignment (MLP-specific Git Re-Basin, after DeepWeightFlow)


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


# ---------------------------------------------------------------- normalization


def fit(corpus, config):
    residual = config["use_residual_weights"]
    epsilon = config["normalization_epsilon"]
    if epsilon <= 0:
        raise ValueError("normalization_epsilon must be positive")
    if corpus.alignment["enabled"] or not corpus.eligible.all():

        def shards():
            for i, e in enumerate(corpus.entries):
                sl = slice(e["start"], e["stop"])
                yield dict(
                    weights=corpus.shard(i),
                    teacher_valid_mask=corpus.mask[sl],
                    validation_mask=corpus.validation[sl],
                    reference_weights=corpus.reference,
                )

        moments = normalization(shards(), corpus.reference)
    else:
        moments = corpus.header["normalization"]
    if moments["count"] != int(corpus.mask[~corpus.validation].sum()):
        raise ValueError("Training count does not match the saved moments")
    means = moments["weight_residuals_mean" if residual else "weights_mean"].double()
    std = moments["std"].double()
    mode = config["normalization"]
    if mode == "global":
        groups = [slice(None)]
    elif mode == "per_layer":
        groups = []
        layers = {}
        for p in corpus.spec:
            key = p["name"].rsplit(".", 1)[0]
            layers.setdefault(key, []).append(torch.arange(p["offset"], p["offset"] + p["size"]))
        groups = [torch.cat(parts) for parts in layers.values()]
    elif mode == "per_parameter":
        groups = []
    else:
        raise ValueError(f"Unknown normalization {mode}")
    # Total variance includes differences between coordinate means in a group.
    for ids in groups:
        mu = means[ids].mean()
        sigma = (std[ids].square() + (means[ids] - mu).square()).mean().sqrt()
        means[ids], std[ids] = mu, sigma
    return dict(
        mean=means.float(),
        scale=std.clamp_min(epsilon).float(),
        origin=corpus.reference.clone() if residual else torch.zeros_like(corpus.reference),
    )


def normalize(w, state):
    return (w - state["origin"] - state["mean"]) / state["scale"]


def inverse(x, state):
    return x * state["scale"] + state["mean"] + state["origin"]


# ---------------------------------------------------------------- PCA (two-pass randomized range finder, bounded memory)


@torch.no_grad()
def fit_pca(corpus, state, config, device, seed):
    moments = {k: v.to(device) for k, v in state.items()}
    dim = len(state["mean"])
    k = config["n_components"]
    if not 1 <= k <= min(dim, corpus.summary()["training_teachers"] - 1):
        raise ValueError("PCA rank exceeds training sample or feature dimension")
    rank = min(k + config["oversampling"], dim)
    rng = torch.Generator(device=device).manual_seed(seed)
    omega = torch.randn(dim, rank, device=device, generator=rng)
    y = torch.zeros_like(omega, dtype=torch.float64)
    total = torch.zeros(dim, device=device, dtype=torch.float64)
    squares = torch.zeros((), device=device, dtype=torch.float64)
    n = 0
    for w, _ in corpus.batches(False, 1024):
        x = normalize(w.to(device), moments)
        total += x.sum(0, dtype=torch.float64)
        squares += x.square().sum(dtype=torch.float64)
        y += x.T @ (x @ omega)
        n += len(x)
    mean = total / n
    y -= n * mean[:, None] * (mean @ omega.double())[None, :]
    basis = torch.linalg.qr(y, mode="reduced").Q.float()
    cov = torch.zeros(rank, rank, device=device, dtype=torch.float64)
    for w, _ in corpus.batches(False, 1024):
        projected = (normalize(w.to(device), moments) - mean.float()) @ basis
        cov += projected.double().T @ projected.double()
    values, vectors = torch.linalg.eigh(cov / n)
    values = values.flip(0).clamp_min(0)
    variance = squares / n - mean.square().sum()
    if not variance > 0:
        raise ValueError("Zero training variance for PCA")
    ratios = values / variance
    threshold = config.get("explained_variance_threshold")
    if threshold is not None:
        if not 0 < threshold <= 1 or ratios[:k].sum() < threshold:
            raise ValueError("Variance threshold unreachable with configured PCA rank cap")
        k = int(torch.searchsorted(ratios.cumsum(0), threshold)) + 1
    components = basis @ vectors.flip(1)[:, :k].float()
    return dict(
        pca_mean=mean.cpu().float(),
        components=components.cpu(),
        explained_ratio=ratios[:k].cpu().float(),
        train_pca_mse=((variance - values[:k].sum()).clamp_min(0) / dim).cpu().float(),
    )
