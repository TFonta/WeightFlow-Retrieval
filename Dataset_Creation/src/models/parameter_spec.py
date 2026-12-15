import torch
from torch.func import functional_call, vmap


def parameter_spec(model):
    offset = 0
    spec = []
    for name, value in model.named_parameters():
        spec.append(dict(name=name, shape=list(value.shape), offset=offset, size=value.numel()))
        offset += value.numel()
    return spec


def flatten(parameters, spec):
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
    if vector.shape[-1] != sum(p["size"] for p in spec):
        raise ValueError("Parameter count differs from the specification")
    return {p["name"]: vector[..., p["offset"]:p["offset"] + p["size"]].reshape(
            *vector.shape[:-1], *p["shape"]) for p in spec}


def batched_forward(model, spec, weights, images):
    def forward(parameters, candidates):
        return functional_call(model, parameters, (candidates,), strict=True)
    return vmap(forward)(unflatten(weights, spec), images)
