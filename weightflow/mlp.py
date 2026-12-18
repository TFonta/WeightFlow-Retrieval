"""The retrieval MLP, its flat parameter format and batched evaluation of many MLPs."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call, vmap

__all__ = [
    "RetrievalMLP",
    "parameter_spec",
    "flatten",
    "unflatten",
    "batched_forward",
    "mlp_scores",
    "retrieval_model",
]


class RetrievalMLP(nn.Module):
    def __init__(self, embedding_dim=512, hidden_dims=(16, 8)):
        super().__init__()
        layers = []
        for width in hidden_dims:
            if width < 1:
                raise ValueError("Hidden widths must be positive")
            layers.extend([nn.Linear(embedding_dim, width), nn.GELU()])
            embedding_dim = width
        self.net = nn.Sequential(*layers, nn.Linear(embedding_dim, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def parameter_spec(model):
    """Record named-parameter order; this is part of the on-disk weight format."""
    offset = 0
    spec = []
    for name, value in model.named_parameters():
        spec.append(dict(name=name, shape=list(value.shape), offset=offset, size=value.numel()))
        offset += value.numel()
    return spec


def flatten(parameters, spec):
    """Pack named tensors into [..., P], retaining any leading batch dimensions."""
    pieces = []
    for field in spec:
        tensor = parameters[field["name"]]
        shape = tuple(field["shape"])
        batch_dims = tensor.ndim - len(shape)
        if batch_dims < 0 or tensor.shape[batch_dims:] != shape:
            raise ValueError(f"Unexpected parameter shape for {field['name']}")
        pieces.append(tensor.reshape(*tensor.shape[:batch_dims], field["size"]))
    return torch.cat(pieces, dim=-1)


def unflatten(vector, spec):
    """View [..., P] vectors as named tensors without changing parameter order."""
    if vector.shape[-1] != sum(p["size"] for p in spec):
        raise ValueError("Parameter count differs from the specification")
    return {
        p["name"]: vector[..., p["offset"] : p["offset"] + p["size"]].reshape(
            *vector.shape[:-1], *p["shape"]
        )
        for p in spec
    }


def batched_forward(model, spec, weights, images):
    """Evaluate B independent MLPs: [B, P] and [B, candidates, D] -> [B, candidates]."""

    def forward(parameters, candidates):
        return functional_call(model, parameters, (candidates,), strict=True)

    return vmap(forward)(unflatten(weights, spec), images)


def mlp_scores(weights, images, spec):
    """Score [B, K, P] networks on shared [I, D] or per-query [B, I, D] images.

    Return [B, K, I] raw MLP scores. Fusing the first linear operation across
    replicas avoids copying image embeddings; subsequent layers retain the
    original Linear/GELU ordering and parameter layout.
    """
    batch_size, num_models, _ = weights.shape
    parameters = unflatten(weights, spec)
    layer_names = [p["name"][:-7] for p in spec if p["name"].endswith(".weight")]
    layer_weights = parameters[layer_names[0] + ".weight"]
    hidden_dim = layer_weights.shape[-2]
    if images.ndim == 2:
        activations = (layer_weights.reshape(-1, layer_weights.shape[-1]) @ images.T).reshape(
            batch_size, num_models, hidden_dim, -1
        )
    else:
        activations = torch.bmm(layer_weights.flatten(1, 2), images.transpose(1, 2)).reshape(
            batch_size, num_models, hidden_dim, -1
        )
    activations = activations + parameters[layer_names[0] + ".bias"][..., None]
    for name in layer_names[1:]:
        layer_weights = parameters[name + ".weight"]
        activations = torch.bmm(
            layer_weights.flatten(0, 1), F.gelu(activations).flatten(0, 1)
        ).reshape(batch_size, num_models, layer_weights.shape[-2], -1)
        activations = activations + parameters[name + ".bias"][..., None]
    return activations.squeeze(2).float()


def retrieval_model(spec):
    matrices = [field["shape"] for field in spec if field["name"].endswith(".weight")]
    return RetrievalMLP(matrices[0][1], [shape[0] for shape in matrices[:-1]])
