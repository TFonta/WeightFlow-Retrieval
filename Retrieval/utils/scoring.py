import torch
import torch.nn.functional as F
from Weights_Generation.common import unflatten
from Retrieval.utils.aggregation import ScoreAccumulator


def mlp_scores(weights, images, spec):
    """Same Linear/GELU sequence as Stage A. Share the first GEMM across replicas."""
    b, k, _ = weights.shape
    params = unflatten(weights, spec)
    names = [p["name"][:-7] for p in spec if p["name"].endswith(".weight")]
    w = params[names[0] + ".weight"]
    h = w.shape[-2]
    if images.ndim == 2:
        x = (w.reshape(-1, w.shape[-1]) @ images.T).reshape(b, k, h, -1)
    else:
        x = torch.bmm(w.flatten(1, 2), images.transpose(1, 2)).reshape(b, k, h, -1)
    x = x + params[names[0] + ".bias"][..., None]
    for name in names[1:]:
        w = params[name + ".weight"]
        x = torch.bmm(w.flatten(0, 1), F.gelu(x).flatten(0, 1)).reshape(b, k, w.shape[-2], -1)
        x = x + params[name + ".bias"][..., None]
    return x.squeeze(2).float()


def cosine(q, images, chunk):
    return torch.cat([q @ z.to(q.device).T for z in images.split(chunk)], dim=1)


@torch.inference_mode()
def score_gallery(
    q,
    images,
    weights,
    spec,
    settings,
    execution,
    *,
    indices=None,
    base=None,
    raw=False,
    individual=False,
):
    """Only [query block, replica block, image block] is scored at once."""
    if len(q) > execution["network_chunk_size"]:
        sub = execution["network_chunk_size"]
        parts = [
            score_gallery(
                q[i : i + sub],
                images,
                weights[i : i + sub],
                spec,
                settings,
                execution,
                indices=None if indices is None else indices[i : i + sub],
                base=None if base is None else base[i : i + sub],
                raw=raw,
                individual=individual,
            )
            for i in range(0, len(q), sub)
        ]
        return torch.cat(parts)
    n = len(images) if indices is None else indices.shape[1]
    result = []
    alpha = settings["alpha"]
    for i in range(0, n, execution["image_chunk_size"]):
        end = min(n, i + execution["image_chunk_size"])
        if indices is None:
            z = images[i:end].to(q.device)
        else:
            z = images[indices[:, i:end].to(images.device)].to(q.device)
        if base is not None:
            clip = base[:, i:end]
        elif indices is None:
            clip = q @ z.T
        else:
            clip = (z @ q.unsqueeze(-1)).squeeze(-1)
        if alpha == 0 and not raw:
            result.append(
                clip[:, None].expand(-1, weights.shape[1], -1).cpu() if individual else clip
            )
            continue
        acc = ScoreAccumulator(
            settings["aggregation"],
            settings["aggregation_temperature"],
            settings["uncertainty_beta"],
        )
        members = []
        for w in weights.split(max(1, execution["network_chunk_size"] // len(q)), dim=1):
            with torch.autocast(
                q.device.type,
                dtype=torch.bfloat16,
                enabled=execution["mixed_precision"] and q.device.type == "cuda",
            ):
                f = mlp_scores(w, z, spec)
            scores = f if raw else clip[:, None] + alpha * f
            if individual:
                members.append(scores.cpu())
            else:
                acc.add(scores)
        result.append(torch.cat(members, 1) if individual else acc.result())
    return torch.cat(result, dim=-1)
