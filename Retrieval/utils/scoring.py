import torch
import torch.nn.functional as F
from Weights_Generation.common import unflatten
from Retrieval.utils.aggregation import ScoreAccumulator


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
    """Score bounded blocks of queries, replicas and candidate images.

    ``indices`` selects a candidate pool per query; ``base`` optionally reuses
    its CLIP scores. Return [B, I] aggregated scores on the query device, or
    [B, K, I] scores on CPU when ``individual=True``. ``raw`` omits the CLIP
    residual formulation for the B9 control and function-space diagnostics.
    """
    if len(q) > execution["network_chunk_size"]:
        query_chunk = execution["network_chunk_size"]
        parts = [
            score_gallery(
                q[start : start + query_chunk],
                images,
                weights[start : start + query_chunk],
                spec,
                settings,
                execution,
                indices=None if indices is None else indices[start : start + query_chunk],
                base=None if base is None else base[start : start + query_chunk],
                raw=raw,
                individual=individual,
            )
            for start in range(0, len(q), query_chunk)
        ]
        return torch.cat(parts)
    candidate_count = len(images) if indices is None else indices.shape[1]
    blocks = []
    alpha = settings["alpha"]
    for start in range(0, candidate_count, execution["image_chunk_size"]):
        stop = min(candidate_count, start + execution["image_chunk_size"])
        if indices is None:
            image_block = images[start:stop].to(q.device)
        else:
            image_block = images[indices[:, start:stop].to(images.device)].to(q.device)
        if base is not None:
            clip_scores = base[:, start:stop]
        elif indices is None:
            clip_scores = q @ image_block.T
        else:
            clip_scores = (image_block @ q.unsqueeze(-1)).squeeze(-1)
        if alpha == 0 and not raw:
            blocks.append(
                clip_scores[:, None].expand(-1, weights.shape[1], -1).cpu()
                if individual
                else clip_scores
            )
            continue
        accumulator = ScoreAccumulator(
            settings["aggregation"],
            settings["aggregation_temperature"],
            settings["uncertainty_beta"],
        )
        members = []
        for weight_block in weights.split(max(1, execution["network_chunk_size"] // len(q)), dim=1):
            with torch.autocast(
                q.device.type,
                dtype=torch.bfloat16,
                enabled=execution["mixed_precision"] and q.device.type == "cuda",
            ):
                residual_scores = mlp_scores(weight_block, image_block, spec)
            scores = residual_scores if raw else clip_scores[:, None] + alpha * residual_scores
            if individual:
                members.append(scores.cpu())
            else:
                accumulator.add(scores)
        blocks.append(torch.cat(members, 1) if individual else accumulator.result())
    return torch.cat(blocks, dim=-1)
