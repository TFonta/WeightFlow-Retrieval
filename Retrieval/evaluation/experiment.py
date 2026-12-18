from pathlib import Path
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from Retrieval.evaluation.metrics import metrics, positive_rank
from Retrieval.evaluation.diversity import diversity
from Retrieval.utils.scoring import cosine, score_gallery
from Retrieval.utils.indexing import GalleryIndex


def defaults(cfg):
    g, r = cfg["generator"], cfg["retrieval"]
    return dict(
        checkpoint=g["checkpoint"],
        k=g["num_samples"],
        steps=g["integration_steps"],
        solver=g["solver"],
        alpha=r["alpha"],
        aggregation=r["aggregation"],
        mode=r["mode"],
        pool=r["candidate_pool_size"],
    )


def settings(cfg, p):
    return dict(cfg["retrieval"], alpha=p["alpha"], aggregation=p["aggregation"])


def condition(method):
    if method == "B5":
        return "shuffled"
    if method == "B6":
        return "null"
    return "correct"


def shuffle_queries(texts, seed):
    rng = torch.Generator().manual_seed(seed + 50001)
    for _ in range(50):
        order = torch.randperm(len(texts), generator=rng)
        perm = torch.empty_like(order)
        perm[order] = order.roll(1)
        if not (texts == texts[perm]).all(1).any():
            return texts[perm]
    raise ValueError("Cannot construct a text derangement")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def weights_for(method, retriever, q, ids, cond, plan, seed):
    if method == "B1":
        return None
    if method in ("B2", "B3", "B4"):
        if method == "B2":
            w = retriever.reference
        elif method == "B3":
            w = retriever.mean
        else:
            w = retriever.random(seed)
        return w.expand(len(q), 1, -1)
    return retriever.generate(
        cond, ids, seed, 1 if method == "B7" else plan["k"], plan["steps"], plan["solver"]
    )


@torch.inference_mode()
def run_group(rt, data, rows, plans, seed, *, measure_diversity=False, keep_ranks=False):
    """Evaluate comparable plans on the same gallery and query rows.

    Plans share a checkpoint and integration schedule. Generate the largest
    ensemble once per condition, then reuse its prefixes for smaller ensembles.
    Each returned pair contains a metrics record and optional per-query ranks.
    """
    cfg, device = rt.cfg, rt.device
    execution = cfg["execution"]
    gallery = data["images"].to(device)
    texts = data["queries"][rows]
    shuffled = (
        shuffle_queries(texts, seed) if any(plan["method"] == "B5" for plan in plans) else None
    )
    index = GalleryIndex(gallery, cfg["retrieval"]["index"])
    ranks = [[] for _ in plans]
    hits = [[] for _ in plans]
    diversities = [[] for _ in plans]
    batch_size = execution["query_batch_size"]
    fixed = {"B2": rt.reference, "B3": rt.mean}
    generated_plans = [plan for plan in plans if plan["method"] not in ("B1", "B2", "B3", "B4")]
    if any(plan["method"] == "B4" for plan in plans):
        fixed["B4"] = rt.random(seed)
    rng = np.random.default_rng(625)
    probe = (
        set(
            rng.choice(
                len(rows), min(len(rows), cfg["evaluation"]["diversity_queries"]), replace=False
            ).tolist()
        )
        if measure_diversity
        else set()
    )
    for start in range(0, len(rows), batch_size):
        query_rows = rows[start : start + batch_size]
        queries = texts[start : start + batch_size].to(device)
        query_ids = data["query_ids"][query_rows]
        positives = data["positives"][query_rows].to(device)
        clip_scores = cosine(queries, gallery, execution["image_chunk_size"])
        clip_ranks = positive_rank(clip_scores, positives)
        draws = {}
        for condition_name in {condition(plan["method"]) for plan in generated_plans}:
            if condition_name == "correct":
                conditioning = queries
            elif condition_name == "shuffled":
                conditioning = shuffled[start : start + batch_size].to(device)
            else:
                conditioning = torch.zeros_like(queries)
            if condition_name == "null" and not rt.null_trained:
                raise ValueError("No trained null condition")
            num_models = max(
                1 if plan["method"] == "B7" else plan["k"]
                for plan in generated_plans
                if condition(plan["method"]) == condition_name
            )
            draws[condition_name] = rt.generate(
                conditioning, query_ids, seed, num_models, plans[0]["steps"], plans[0]["solver"]
            )
        pools = {}
        for pool_size in {plan["pool"] for plan in plans if plan["mode"] == "two_stage"}:
            pools[pool_size] = index.candidates(queries, clip_scores, pool_size).sort(1).values
        for plan_index, plan in enumerate(plans):
            method = plan["method"]
            candidate_indices = pools[plan["pool"]] if plan["mode"] == "two_stage" else None
            candidate_scores = (
                clip_scores
                if candidate_indices is None
                else clip_scores.gather(1, candidate_indices)
            )
            if candidate_indices is not None:
                hits[plan_index].append(
                    (candidate_indices == positives[:, None]).any(1).cpu().numpy()
                )
            if method == "B1":
                rank = clip_ranks
            else:
                if method in ("B2", "B3", "B4"):
                    weights = fixed[method].expand(len(queries), 1, -1)
                else:
                    weights = draws[condition(method)][:, : 1 if method == "B7" else plan["k"]]
                scoring_settings = settings(cfg, plan)
                if method == "B9":
                    scoring_settings["aggregation"] = "mean"
                score = score_gallery(
                    queries,
                    gallery,
                    weights,
                    rt.spec,
                    scoring_settings,
                    execution,
                    indices=candidate_indices,
                    base=candidate_scores,
                    raw=method == "B9",
                )
                if not score.isfinite().all():
                    raise FloatingPointError("Nonfinite image scores")
                rank = positive_rank(score, positives, candidate_indices, clip_ranks)
                probe_rows = [j for j in range(len(queries)) if start + j in probe]
                if weights.shape[1] > 1 and probe_rows:
                    probe_indices = torch.tensor(probe_rows, device=device)
                    raw = score_gallery(
                        queries[probe_indices],
                        gallery,
                        weights[probe_indices],
                        rt.spec,
                        scoring_settings,
                        execution,
                        indices=None
                        if candidate_indices is None
                        else candidate_indices[probe_indices],
                        base=candidate_scores[probe_indices],
                        raw=True,
                        individual=True,
                    ).numpy()
                    member_scores = (
                        raw
                        if method == "B9"
                        else candidate_scores[probe_indices].cpu().numpy()[:, None]
                        + scoring_settings["alpha"] * raw
                    )
                    diversities[plan_index].extend(
                        diversity(f, v, cfg["evaluation"]["overlap_k"])
                        for f, v in zip(raw, member_scores)
                    )
            ranks[plan_index].append(rank.cpu().numpy())
    results = []
    for plan, query_ranks, candidate_hits, diversity_rows in zip(plans, ranks, hits, diversities):
        query_ranks = np.concatenate(query_ranks)
        item = dict(
            **plan,
            seed=seed,
            **metrics(query_ranks),
            candidate_recall=100 * np.concatenate(candidate_hits).mean()
            if candidate_hits
            else 100.0,
        )
        if diversity_rows:
            item.update(
                pd.DataFrame(diversity_rows).mean().to_dict(), diversity_queries=len(diversity_rows)
            )
        results.append((item, query_ranks if keep_ranks else None))
    return results


@torch.inference_mode()
def benchmark(rt, data, rows, p, seed, encoder=None):
    """Standalone warm cached-query throughput, including candidate search and stable top-k."""
    cfg, device = rt.cfg, rt.device
    ex = cfg["execution"]
    gallery = data["images"].to(device)
    index = GalleryIndex(gallery, cfg["retrieval"]["index"])
    # Prepare the comparison condition outside the timed request.
    q = data["queries"][rows].to(device)
    ids = data["query_ids"][rows]
    cond = q if p["method"] != "B6" else torch.zeros_like(q)
    if p["method"] == "B5":
        cond = shuffle_queries(q.cpu(), seed).to(device)
    fixed = (
        weights_for(p["method"], rt, q, ids, cond, p, seed)
        if p["method"] in ("B2", "B3", "B4")
        else None
    )
    captions = [data["captions"][i] for i in rows.tolist()] if encoder is not None else None

    def once(n, online=False):
        gen = score_time = 0.0
        sync(device)
        start = perf_counter()
        for i in range(0, n, ex["query_batch_size"]):
            qq = q[i : min(n, i + ex["query_batch_size"])]
            sl = slice(i, i + len(qq))
            if online:
                qq = encoder.encode(captions[sl], text=True)
                sync(device)
            t = perf_counter()
            conditioning = cond[sl] if p["method"] in ("B5", "B6") else qq
            w = (
                fixed[sl]
                if fixed is not None
                else weights_for(p["method"], rt, qq, ids[sl], conditioning, p, seed)
            )
            sync(device)
            if p["method"] in ("B5", "B6", "B7", "B8", "B9"):
                gen += perf_counter() - t
            t = perf_counter()
            clip = cosine(qq, gallery, ex["image_chunk_size"])
            idx = None
            if p["mode"] == "two_stage":
                idx = index.candidates(qq, clip, p["pool"]).sort(1).values
            base = clip if idx is None else clip.gather(1, idx)
            if w is None:
                score = base
            else:
                s = settings(cfg, p)
                if p["method"] == "B9":
                    s["aggregation"] = "mean"
                score = score_gallery(
                    qq, gallery, w, rt.spec, s, ex, indices=idx, base=base, raw=p["method"] == "B9"
                )
            sync(device)
            score_time += perf_counter() - t
            best = score.argsort(dim=1, descending=True, stable=True)[:, :10]
            (idx.gather(1, best) if idx is not None else best).cpu()
            score.gather(1, best).cpu()
        sync(device)
        return np.array([gen, score_time, perf_counter() - start]) * 1000 / n

    once(min(len(q), ex["query_batch_size"]))
    if encoder is not None:
        once(len(q), online=True)
    resident = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times = np.median([once(len(q)) for _ in range(3)], axis=0)
    online_times = (
        {}
        if encoder is None
        else dict(raw_end_to_end_ms=float(np.median([once(len(q), True)[2] for _ in range(3)])))
    )
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    return dict(
        generation_ms=times[0],
        scoring_ms=times[1],
        end_to_end_ms=times[2],
        peak_gpu_mib=peak / 2**20,
        incremental_peak_mib=(peak - resident) / 2**20,
        benchmark_queries=len(rows),
        **online_times,
    )


def write_frame(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(path)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
