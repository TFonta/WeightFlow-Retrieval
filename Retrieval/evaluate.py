import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from collections import defaultdict
import json
import numpy as np
import pandas as pd
import torch

from Weights_Generation.common import read_config, resolve
from Retrieval.data import Encoder, cache_split, read_audit
from Retrieval.evaluation.experiment import benchmark, defaults, run_group, save_json, write_frame
from Retrieval.evaluation.metrics import metrics
from Retrieval.models.generated_retriever import Retriever
from Retrieval.run_ablations import signature


def cluster_comparisons(store, data, seeds, proposal):
    """Image-cluster paired bootstrap, averaging seed-specific outcomes before resampling."""
    rng = np.random.default_rng(1329)
    image = data["positives"].numpy()
    counts = np.bincount(image)
    rows = []
    for method in dict.fromkeys(["B7", "B8", proposal]):
        for comparator in ("B1", "B2", "B3", "B4", "B5", "B6"):
            if method == comparator or f"exhaustive_{comparator}_{seeds[0]}" not in store:
                continue
            new = np.stack([store[f"exhaustive_{method}_{seed}"] for seed in seeds])
            old = np.stack([store[f"exhaustive_{comparator}_{seed}"] for seed in seeds])

            def hits(r):
                return sum((r <= k).astype(float) for k in (1, 5, 10)) / 3

            delta = 100 * (hits(new) - hits(old)).mean(0)
            sums = np.bincount(image, weights=delta, minlength=len(counts))
            estimated = []
            for _ in range(10):
                draw = rng.integers(len(counts), size=(100, len(counts)))
                estimated.extend((sums[draw].sum(1) / counts[draw].sum(1)).tolist())
            lo, hi = np.quantile(estimated, [0.025, 0.975])
            rows.append(
                dict(
                    method=method,
                    comparator=comparator,
                    delta_mean_recall_pp=delta.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    rank_improved_pct=100 * (new < old).mean(),
                    rank_unchanged_pct=100 * (new == old).mean(),
                    rank_worsened_pct=100 * (new > old).mean(),
                )
            )
    return rows


def evaluate(cfg, split):
    torch.set_num_threads(3)
    out = resolve(cfg["output"])
    audit = read_audit(cfg)
    rt = Retriever(cfg)
    selection_path = out / "selection.json"
    if selection_path.exists():
        decision = json.loads(selection_path.read_text())
        if decision["signature"] != signature(cfg):
            raise ValueError(
                "Validation selection does not match the current configuration/checkpoints"
            )
        ensemble = decision["ensemble"]
    elif split == "test":
        raise ValueError("Run validation ablations before evaluating test")
    else:
        ensemble = dict(defaults(cfg), method="B8")
        decision = dict(ensemble=ensemble, preferred=ensemble, pool=ensemble["pool"])
    rt = Retriever(cfg, ensemble["checkpoint"], rt.stage)
    d = cache_split(cfg, split)
    rows = torch.arange(len(d["queries"]))
    seeds = cfg["evaluation"]["seeds"]
    unseen = ~np.isin(
        d["query_ids"].numpy(), audit["splits"][split]["repeated_training_text_query_ids"]
    )
    encoder = Encoder(rt.encoder, rt.device)
    plans = []
    skipped = []
    for mode in ("exhaustive", "two_stage"):
        for i in range(1, 10):
            method = f"B{i}"
            if i == 6 and not rt.null_trained:
                skipped.append(method)
                continue
            p = dict(ensemble, method=method, mode=mode, pool=decision["pool"])
            if i == 7:
                p["k"] = 1
                if decision["preferred"]["method"] == "B7":
                    p.update(decision["preferred"], mode=mode, pool=decision["pool"])
            plans.append(p)
    batches = defaultdict(list)
    for p in plans:
        batches[p["checkpoint"], p["steps"], p["solver"]].append(p)
    folder = out / split
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    store = dict(query_ids=d["query_ids"].numpy(), positives=d["positives"].numpy(), unseen=unseen)
    for (cp, _, _), variants in batches.items():
        if rt.path != resolve(cp):
            rt = Retriever(cfg, cp, rt.stage)
        for seed in seeds:
            print(f"{split} seed {seed}: {len(variants)} comparisons", flush=True)
            result = run_group(rt, d, rows, variants, seed, measure_diversity=True, keep_ranks=True)
            for record, r in result:
                record.update(
                    benchmark(
                        rt, d, rows[: cfg["evaluation"]["benchmark_queries"]], record, seed, encoder
                    )
                )
                record.update(
                    split=split, subset="all", locked_preference=decision["preferred"]["method"]
                )
                store[f"{record['mode']}_{record['method']}_{seed}"] = r
                records.append(record)
                description = {
                    key: record[key]
                    for key in (*ensemble.keys(), "seed", "split", "locked_preference")
                }
                records.append(description | metrics(r[unseen]) | dict(subset="unseen_text"))
            write_frame(records, folder / "per_seed.csv")
    for record in records:
        if record["subset"] == "unseen_text":
            base = store[f"exhaustive_B1_{record['seed']}"][unseen]
            record["candidate_recall"] = (
                100 * float((base <= record["pool"]).mean())
                if record["mode"] == "two_stage"
                else 100.0
            )
        record["networks_scored"] = (
            0
            if record["method"] == "B1"
            else 1
            if record["method"] in ("B2", "B3", "B4", "B7")
            else record["k"]
        )
    write_frame(records, folder / "per_seed.csv")
    df = pd.DataFrame(records)
    values = [
        "r1",
        "r5",
        "r10",
        "mean_recall",
        "mrr",
        "median_rank",
        "mean_rank",
        "candidate_recall",
        "generation_ms",
        "scoring_ms",
        "end_to_end_ms",
        "raw_end_to_end_ms",
        "peak_gpu_mib",
        "incremental_peak_mib",
        "spearman",
        "top_k_overlap",
        "function_rms",
        "score_std",
    ]
    summary = df.groupby(["subset", "mode", "method"])[[v for v in values if v in df]].agg(
        ["mean", "std"]
    )
    summary.columns = ["_".join(v) for v in summary.columns]
    summary.reset_index().to_csv(folder / "summary.csv", index=False)
    np.savez_compressed(folder / "ranks.npz", **store)
    write_frame(
        cluster_comparisons(store, d, seeds, decision["preferred"]["method"]), folder / "paired.csv"
    )
    save_json(
        dict(
            split=split,
            queries=len(rows),
            unseen_text_queries=int(unseen.sum()),
            images=len(d["images"]),
            selection=decision,
            skipped_baselines=sorted(set(skipped)),
        ),
        folder / "protocol.json",
    )
    print(summary.loc[("all", "exhaustive"), ["r1_mean", "mean_recall_mean", "mrr_mean"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Held-out caption-to-image evaluation")
    p.add_argument("--config", default="Retrieval/configs/retrieval.yaml")
    p.add_argument("--split", choices=["val", "test"])
    a = p.parse_args()
    cfg = read_config(a.config)
    evaluate(cfg, a.split or cfg["data"]["split"])
