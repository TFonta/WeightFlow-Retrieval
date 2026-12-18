"""Semantic positives: images of a caption's nearest training captions (FAISS)."""

import json
from pathlib import Path

import numpy as np
import torch

from weightflow.io import file_digest, load_tensor, save_tensor

__all__ = ["mine"]


def mine(cfg, f, h, signature, out):
    """Find up to ``max_positive_images`` semantic positives per query via caption neighbors.

    Neighborhoods are cached in ``out/neighbors.pt`` (keyed by ``signature``); a short
    report goes to ``out/mining.json``.
    """
    import faiss

    out = Path(out)
    opt = cfg["semantic_mining"]
    cache = out / "neighbors.pt"
    if cache.exists() and opt["cache_neighbors"]:
        result = load_tensor(cache)
        if result["signature"] != signature:
            raise ValueError("Cached neighborhoods belong to another configuration")
        return result
    ann = Path(h["metadata"]["config"]["dataset"]["annotations"]).expanduser()
    if file_digest(ann) != f["metadata"]["annotation_sha256"]:
        raise ValueError("Unexpected COCO annotation file")
    splits = {"train"}
    if cfg["dataset"].get("include_restval", False):
        splits.add("restval")
    records = [r for r in json.loads(ann.read_text())["images"] if r["split"] in splits]
    train = {r["cocoid"] for r in records}
    gallery = torch.tensor([i for i, v in enumerate(f["image_ids"].tolist()) if v in train])
    mapping = f["caption_to_image"]
    rows = torch.where(torch.isin(mapping, gallery))[0]
    if set(f["caption_ids"][rows].tolist()) != {s["sentid"] for r in records for s in r["sentences"]}:
        raise ValueError("Feature cache captions differ from the annotation file")
    seed = cfg["training"]["seed"]
    count = cfg["dataset"]["max_queries"]
    k, limit = opt["caption_neighbors"], opt["max_positive_images"]
    frac, temp = opt["heldout_positive_fraction"], opt["positive_temperature"]
    if not (
        0 < count <= len(rows)
        and 0 < k < len(rows)
        and limit >= 1
        and 0 <= frac < 1
        and temp > 0
        and opt["original_positive_weight"] > 0
        and opt["backend"] == "faiss"
    ):
        raise ValueError("Invalid mining settings")
    selected = rows[
        torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed))[:count]
    ]
    faiss.omp_set_num_threads(8)
    index = faiss.IndexFlatIP(f["query_embeddings"].shape[1])
    index.add(f["query_embeddings"][rows].numpy())
    groups, sims, split, examples, neighbor_ids, neighbor_scores = [], [], [], [], [], []
    for batch in selected.split(128):
        scores, matches = index.search(f["query_embeddings"][batch].numpy(), k + 1)
        for q, values, neighbors in zip(batch.tolist(), scores, rows[matches].numpy()):
            primary = mapping[q].item()
            best = {}
            keep = np.flatnonzero(neighbors != q)[:k]
            neighbor_ids.append(f["caption_ids"][neighbors[keep]])
            neighbor_scores.append(torch.from_numpy(values[keep]))
            for j in keep:
                other, sim = int(neighbors[j]), float(np.clip(values[j], -1, 1))
                if opt["min_text_similarity"] is not None and sim < opt["min_text_similarity"]:
                    continue
                image = mapping[other].item()
                if image != primary and image not in best:
                    best[image] = (sim, other)
            chosen = list(best)[: limit - 1]
            rng = np.random.default_rng([seed, int(f["caption_ids"][q]), 923])
            n = min(max(0, len(chosen) - 1), max(int(frac > 0), round(frac * len(chosen))))
            held = sorted(rng.choice(np.arange(1, len(chosen) + 1), n, replace=False).tolist())
            groups.append([primary, *chosen])
            sims.append([1.0, *[best[i][0] for i in chosen]])
            split.append(held)
            if len(examples) < 8:
                examples.append(
                    dict(
                        caption=f["captions"][q],
                        neighbors=[[f["captions"][best[i][1]], best[i][0]] for i in chosen],
                    )
                )
    result = dict(
        signature=signature,
        selected=selected,
        gallery=gallery,
        groups=groups,
        similarities=sims,
        heldout_offsets=split,
        neighbor_caption_ids=torch.stack(neighbor_ids),
        neighbor_similarities=torch.stack(neighbor_scores),
    )
    out.mkdir(parents=True, exist_ok=True)
    observed = [v for group in sims for v in group[1:]]

    def quantiles(x):
        return np.quantile(x, [0, 0.1, 0.5, 0.9, 1]).tolist() if len(x) else []

    report = dict(
        queries=count,
        training_images=len(gallery),
        training_captions=len(rows),
        similarity_quantiles_min_p10_p50_p90_max=quantiles(observed),
        neighbor_similarity_quantiles=quantiles(result["neighbor_similarities"].numpy()),
        positive_count_quantiles=quantiles([len(g) for g in groups]),
        heldout_count=sum(map(len, split)),
        examples=examples,
    )
    (out / "mining.json").write_text(json.dumps(report, indent=2))
    if opt["cache_neighbors"]:
        save_tensor(result, cache)
    return result
