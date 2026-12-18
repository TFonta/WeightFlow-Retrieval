"""Generate query-specific scorers from a Stage B checkpoint and rank a gallery with them."""

import torch

from weightflow.clip import clip_cache_dir
from weightflow.flow.models import WeightFlow
from weightflow.io import device_for, load_tensor, resolve
from weightflow.mlp import flatten, retrieval_model
from weightflow.retrieval.scoring import GalleryIndex, cosine, score_gallery, streaming_topk

__all__ = ["initial_noise", "resolved_alpha", "Retriever"]


def resolved_alpha(cfg, stage):
    """The configured residual strength, or Stage A's teacher alpha when it is null."""
    alpha = cfg["retrieval"]["alpha"]
    return stage["metadata"]["config"]["teacher"]["alpha"] if alpha is None else alpha


def initial_noise(ids, k, dim, seed, std, device):
    # Draw padded rows so prefixes are identical across K and query batch sizes.
    width = ((dim + 15) // 16) * 16
    draws = []
    for cid in ids.tolist():
        rng = torch.Generator().manual_seed(
            (int(cid) * 1000003 + int(seed) * 2147483647) % (2**63 - 1)
        )
        draws.append(torch.randn(k, width, generator=rng)[:, :dim])
    return torch.stack(draws).flatten(0, 1).to(device) * std


class Retriever:
    """Load a compatible Stage A/B pair and generate query-specific image scorers."""

    def __init__(self, cfg, checkpoint=None, stage=None):
        self.cfg = cfg
        self.device = device_for(cfg["execution"]["device"])
        self.path = resolve(checkpoint or cfg["generator"]["checkpoint"])
        checkpoint_state = load_tensor(self.path)
        self.stage = stage if stage is not None else load_tensor(resolve(cfg["data"]["stage_a"]))
        self.spec = self.stage["parameter_spec"]
        if (
            checkpoint_state["run_id"] != self.stage["metadata"]["run_id"]
            or self.spec != checkpoint_state["parameter_spec"]
            or not torch.equal(
                self.stage["reference_weights"], checkpoint_state["reference_weights"]
            )
            or checkpoint_state["encoder"] != self.stage["metadata"]["encoder"]
        ):
            raise ValueError("Stage A and generator checkpoint are incompatible")
        self.model = WeightFlow(
            checkpoint_state["config"],
            checkpoint_state["text_dim"],
            checkpoint_state["preprocessing"],
        )
        state_key = "ema" if cfg["generator"]["use_ema"] and "ema" in checkpoint_state else "field"
        self.model.field.load_state_dict(checkpoint_state[state_key])
        self.model.to(self.device).eval()
        self.encoder = checkpoint_state["encoder"]
        self.null_trained = (
            checkpoint_state["config"]["flow_matching"].get("null_condition_probability", 0) > 0
        )
        self.std = checkpoint_state["config"]["flow_matching"]["source_std"]
        self.original_alpha = self.stage["metadata"]["config"]["teacher"]["alpha"]
        self.alpha = resolved_alpha(cfg, self.stage)  # never written back into ``cfg``
        self.clip_cache = clip_cache_dir(self.stage["metadata"])
        self.reference = self.stage["reference_weights"].to(self.device)
        self.mean = self.stage["normalization"]["weights_mean"].to(self.device)

    @torch.inference_mode()
    def generate(self, q, ids, seed, k, steps, solver):
        noise = initial_noise(ids, k, self.model.dim, seed, self.std, self.device)
        return self.model.generate(q, k, steps, solver, initial_noise=noise)

    def random(self, seed):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 4549)
            module = retrieval_model(self.spec)
            return flatten(dict(module.named_parameters()), self.spec).detach().to(self.device)

    @torch.inference_mode()
    def retrieve(self, q, ids, images, *, seed=42, top_k=10, individual=False):
        """Return ranked gallery row indices and scores for each query.

        Exhaustive retrieval streams image chunks. Two-stage retrieval reranks
        CLIP candidates and appends the remaining CLIP tail when top_k exceeds
        the candidate pool. Stable sorting preserves gallery order for ties.
        """
        results = []
        generation, execution = self.cfg["generator"], self.cfg["execution"]
        retrieval = dict(self.cfg["retrieval"])
        if retrieval["alpha"] is None:
            retrieval["alpha"] = self.alpha
        if (
            q.ndim != 2
            or images.ndim != 2
            or images.shape[1] != q.shape[1]
            or ids.shape != (len(q),)
        ):
            raise ValueError(
                "Expected query and image matrices with matching widths and one ID per query"
            )
        if (
            min(
                len(images),
                top_k,
                execution["query_batch_size"],
                execution["network_chunk_size"],
                execution["image_chunk_size"],
            )
            < 1
        ):
            raise ValueError("Gallery size, top_k and execution chunk sizes must be positive")
        two_stage = retrieval["mode"] == "two_stage"
        if retrieval["mode"] not in ("exhaustive", "two_stage") or (
            two_stage and retrieval["candidate_pool_size"] < 1
        ):
            raise ValueError("Invalid retrieval mode or candidate pool size")
        index = GalleryIndex(images, retrieval["index"]) if two_stage else None
        for texts, caption_ids in zip(
            q.split(execution["query_batch_size"]), ids.split(execution["query_batch_size"])
        ):
            if not len(texts):
                continue
            texts = texts.to(self.device)
            weights = self.generate(
                texts,
                caption_ids,
                seed,
                generation["num_samples"],
                generation["integration_steps"],
                generation["solver"],
            )
            chunk = execution["image_chunk_size"]
            if not individual and index is None:
                scores, candidate_indices = streaming_topk(
                    images,
                    lambda z: score_gallery(texts, z, weights, self.spec, retrieval, execution),
                    top_k,
                    chunk,
                )
                results.append(dict(indices=candidate_indices.cpu(), scores=scores.cpu()))
                continue
            candidate_indices = candidate_scores = tail_indices = tail_scores = None
            if index is not None:
                pool_size = min(retrieval["candidate_pool_size"], len(images))
                if individual:
                    full_clip_scores = cosine(texts, images, chunk)
                    clip_idx = index.candidates(texts, full_clip_scores, max(pool_size, top_k))
                    clip_scores = full_clip_scores.gather(1, clip_idx)
                else:
                    clip_scores, clip_idx = index.search(texts, max(pool_size, top_k), chunk)
                candidate_indices, by_id = clip_idx[:, :pool_size].sort(1)
                candidate_scores = clip_scores[:, :pool_size].gather(1, by_id)
                tail_indices, tail_scores = clip_idx[:, pool_size:], clip_scores[:, pool_size:]
            else:
                full_clip_scores = candidate_scores = cosine(texts, images, chunk)
            scoring_args = (texts, images, weights, self.spec, retrieval, execution)
            scores = score_gallery(*scoring_args, indices=candidate_indices, base=candidate_scores)
            order = scores.argsort(dim=1, descending=True, stable=True)
            gallery_order = (
                order if candidate_indices is None else candidate_indices.gather(1, order)
            )
            sorted_scores = scores.gather(1, order)
            if tail_indices is not None and tail_indices.shape[1]:
                gallery_order = torch.cat((gallery_order, tail_indices), 1)
                sorted_scores = torch.cat((sorted_scores, tail_scores), 1)
            item = dict(
                indices=gallery_order[:, :top_k].cpu(), scores=sorted_scores[:, :top_k].cpu()
            )
            if individual:
                item["members"] = score_gallery(
                    *scoring_args, indices=candidate_indices, base=candidate_scores, individual=True
                )
                item["candidates"] = None if candidate_indices is None else candidate_indices.cpu()
                item["clip"] = full_clip_scores.cpu()
                item["aggregate"] = scores.cpu()
            results.append(item)
        return results
