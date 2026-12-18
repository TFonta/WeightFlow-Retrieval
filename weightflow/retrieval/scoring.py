"""Gallery scoring: replica aggregation, bounded-memory scoring and top-k search."""

import math

import torch

from weightflow.mlp import mlp_scores

__all__ = [
    "ScoreAccumulator",
    "cosine",
    "score_gallery",
    "streaming_topk",
    "GalleryIndex",
]


# ---------------------------------------------------------------- aggregation (population variance)


class ScoreAccumulator:
    def __init__(self, mode, temperature=0.1, beta=0.1):
        if mode not in {"mean", "max", "logsumexp", "uncertainty"} or temperature <= 0 or beta < 0:
            raise ValueError("Invalid aggregation settings")
        self.mode, self.temperature, self.beta = mode, temperature, beta
        self.count = 0

    def add(self, scores):
        scores = scores.float()
        n = scores.shape[1]
        if self.mode == "max":
            block = scores.amax(1)
            self.value = block if not self.count else torch.maximum(self.value, block)
        elif self.mode == "logsumexp":
            block = torch.logsumexp(scores / self.temperature, 1)
            self.value = block if not self.count else torch.logaddexp(self.value, block)
        else:
            block = scores.mean(1)
            if self.mode == "uncertainty":
                m2 = (scores - block[:, None]).square().sum(1)
            if not self.count:
                self.value = block
                if self.mode == "uncertainty":
                    self.m2 = m2
            else:
                delta = block - self.value
                if self.mode == "uncertainty":
                    self.m2 += m2 + delta.square() * (self.count * n / (self.count + n))
                self.value = self.value + delta * (n / (self.count + n))
        self.count += n

    def result(self):
        if self.mode == "logsumexp":
            return self.temperature * (self.value - math.log(self.count))
        if self.mode == "uncertainty":
            return self.value - self.beta * (self.m2 / self.count).sqrt()
        return self.value


# ---------------------------------------------------------------- scoring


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


# ---------------------------------------------------------------- search


def streaming_topk(images, score_block, k, chunk):
    """Keep the best k across disjoint blocks visited in gallery order."""
    best_scores = best_ids = None
    for start in range(0, len(images), chunk):
        scores = score_block(images[start : start + chunk])
        ids = torch.arange(start, start + scores.shape[1], device=scores.device).expand_as(scores)
        if best_scores is not None:
            scores = torch.cat((best_scores, scores), 1)
            ids = torch.cat((best_ids, ids), 1)
        order = scores.argsort(dim=1, descending=True, stable=True)[:, :k]
        best_scores = scores.gather(1, order)
        best_ids = ids.gather(1, order)
    return best_scores, best_ids


class GalleryIndex:
    def __init__(self, images, backend="torch"):
        self.images = images
        self.index = None
        if backend == "faiss":
            import faiss

            self.index = faiss.IndexFlatIP(images.shape[1])
            self.index.add(images.cpu().contiguous().numpy())
        elif backend != "torch":
            raise ValueError(f"Unknown index backend {backend}")

    def search(self, q, k, chunk):
        """Return ordered cosine scores and rows, without a full score matrix."""
        k = min(k, len(self.images))
        if self.index is None:
            return streaming_topk(self.images, lambda z: q @ z.to(q.device).T, k, chunk)
        # Fetch a spare neighbor to detect ties or numerical ambiguity at the cutoff.
        n = min(k + 1, len(self.images))
        distances, indices = self.index.search(q.cpu().contiguous().numpy(), n)
        idx = torch.as_tensor(indices[:, :k].copy(), device=q.device).sort(1).values
        parts = []
        for rows in idx.split(chunk, dim=1):
            z = self.images[rows.to(self.images.device)].to(q.device)
            parts.append((z @ q.unsqueeze(-1)).squeeze(-1))
        scores = torch.cat(parts, dim=1)
        order = scores.argsort(dim=1, descending=True, stable=True)
        scores, idx = scores.gather(1, order), idx.gather(1, order)
        if n > k:
            boundary = torch.from_numpy(distances[:, k - 1] - distances[:, k]).to(q.device)
            close = boundary <= 1e-5
            if close.any():
                tied = q[close]
                scores[close], idx[close] = streaming_topk(
                    self.images, lambda block: tied @ block.to(q.device).T, k, chunk
                )
        return scores, idx

    def candidates(self, q, clip, m):
        if m < 1:
            raise ValueError("candidate_pool_size must be positive")
        m = min(m, len(self.images))
        if self.index is None:
            return clip.argsort(dim=1, descending=True, stable=True)[:, :m]
        _, inds = self.index.search(q.cpu().contiguous().numpy(), m)
        idx = torch.as_tensor(inds, device=q.device).sort(1).values
        scores = clip.gather(1, idx)
        order = scores.argsort(dim=1, descending=True, stable=True)
        idx = idx.gather(1, order)
        # Reconcile boundary ties/roundoff against the supplied FP32 CLIP scores.
        boundary = clip.gather(1, idx[:, -1:])
        ambiguous = (clip >= boundary).sum(1) > m
        if ambiguous.any():
            idx[ambiguous] = clip[ambiguous].argsort(dim=1, descending=True, stable=True)[:, :m]
        return idx
