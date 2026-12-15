import torch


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
