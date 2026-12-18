import torch
from Weights_Generation.common import stage_a_moments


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

        moments = stage_a_moments(shards(), corpus.reference)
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
