import torch
from Weights_Generation.common import device_for, flatten, load_tensor, resolve, retrieval_model
from Weights_Generation.models.generator import WeightFlow
from Retrieval.utils.indexing import GalleryIndex, streaming_topk
from Retrieval.utils.scoring import cosine, score_gallery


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
    def __init__(self, cfg, checkpoint=None, stage=None):
        self.cfg = cfg
        self.device = device_for(cfg["execution"]["device"])
        self.path = resolve(checkpoint or cfg["generator"]["checkpoint"])
        c = load_tensor(self.path)
        self.stage = stage if stage is not None else load_tensor(resolve(cfg["data"]["stage_a"]))
        self.spec = self.stage["parameter_spec"]
        if (
            c["run_id"] != self.stage["metadata"]["run_id"]
            or self.spec != c["parameter_spec"]
            or not torch.equal(self.stage["reference_weights"], c["reference_weights"])
            or c["encoder"] != self.stage["metadata"]["encoder"]
        ):
            raise ValueError("Stage A and generator checkpoint are incompatible")
        self.model = WeightFlow(c["config"], c["text_dim"], c["preprocessing"])
        key = "ema" if cfg["generator"]["use_ema"] and "ema" in c else "field"
        self.model.field.load_state_dict(c[key])
        self.model.to(self.device).eval()
        self.encoder = c["encoder"]
        self.null_trained = c["config"]["flow_matching"].get("null_condition_probability", 0) > 0
        self.std = c["config"]["flow_matching"]["source_std"]
        self.original_alpha = self.stage["metadata"]["config"]["teacher"]["alpha"]
        if cfg["retrieval"]["alpha"] is None:
            cfg["retrieval"]["alpha"] = self.original_alpha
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
        result = []
        g, r, e = self.cfg["generator"], self.cfg["retrieval"], self.cfg["execution"]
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
                e["query_batch_size"],
                e["network_chunk_size"],
                e["image_chunk_size"],
            )
            < 1
        ):
            raise ValueError("Gallery size, top_k and execution chunk sizes must be positive")
        two_stage = r["mode"] == "two_stage"
        if r["mode"] not in ("exhaustive", "two_stage") or (
            two_stage and r["candidate_pool_size"] < 1
        ):
            raise ValueError("Invalid retrieval mode or candidate pool size")
        index = GalleryIndex(images, r["index"]) if two_stage else None
        for texts, cids in zip(q.split(e["query_batch_size"]), ids.split(e["query_batch_size"])):
            if not len(texts):
                continue
            texts = texts.to(self.device)
            w = self.generate(
                texts, cids, seed, g["num_samples"], g["integration_steps"], g["solver"]
            )
            chunk = e["image_chunk_size"]
            if not individual and index is None:
                scores, idx = streaming_topk(
                    images, lambda z: score_gallery(texts, z, w, self.spec, r, e), top_k, chunk
                )
                result.append(dict(indices=idx.cpu(), scores=scores.cpu()))
                continue
            idx = sub = tail = tail_scores = None
            if index is not None:
                m = min(r["candidate_pool_size"], len(images))
                if individual:
                    base = cosine(texts, images, chunk)
                    clip_idx = index.candidates(texts, base, max(m, top_k))
                    clip_scores = base.gather(1, clip_idx)
                else:
                    clip_scores, clip_idx = index.search(texts, max(m, top_k), chunk)
                idx, by_id = clip_idx[:, :m].sort(1)
                sub = clip_scores[:, :m].gather(1, by_id)
                tail, tail_scores = clip_idx[:, m:], clip_scores[:, m:]
            else:
                base = sub = cosine(texts, images, chunk)
            args = (texts, images, w, self.spec, r, e)
            scores = score_gallery(*args, indices=idx, base=sub)
            order = scores.argsort(dim=1, descending=True, stable=True)
            gallery_order = order if idx is None else idx.gather(1, order)
            sorted_scores = scores.gather(1, order)
            if tail is not None and tail.shape[1]:
                gallery_order = torch.cat((gallery_order, tail), 1)
                sorted_scores = torch.cat((sorted_scores, tail_scores), 1)
            item = dict(
                indices=gallery_order[:, :top_k].cpu(), scores=sorted_scores[:, :top_k].cpu()
            )
            if individual:
                item["members"] = score_gallery(*args, indices=idx, base=sub, individual=True)
                item["candidates"] = None if idx is None else idx.cpu()
                item["clip"] = base.cpu()
                item["aggregate"] = scores.cpu()
            result.append(item)
        return result
