"""Secondary controls with separately validation-tuned residual strengths."""

import json
import numpy as np
import pandas as pd
import torch

from Retrieval.data import cache_split, read_audit
from Retrieval.evaluation.experiment import run_group, save_json, write_frame
from Retrieval.models.generated_retriever import Retriever
from Retrieval.run_ablations import signature
from Weights_Generation.common import resolve


def controls(cfg):
    torch.set_num_threads(3)
    read_audit(cfg)
    out = resolve(cfg["output"])
    selection = json.loads((out / "selection.json").read_text())
    p = selection["ensemble"]
    rt = Retriever(cfg, p["checkpoint"])
    if selection["signature"] != signature(cfg):
        raise ValueError("Locked selection is incompatible")
    seeds = cfg["evaluation"]["seeds"]
    plans = [dict(p, method=m, k=1, alpha=a) for m in ("B3", "B7") for a in cfg["sweeps"]["alpha"]]
    folder = out / "independent_alpha"
    d = cache_split(cfg, "val")
    rows = torch.arange(len(d["queries"]))
    log = []
    for seed in seeds:
        for record, _ in run_group(rt, d, rows, plans, seed):
            log.append(record)
    write_frame(log, folder / "validation.csv")
    quality = pd.DataFrame(log).groupby(["method", "alpha"]).mean_recall.mean()
    chosen = [dict(p, method=m, k=1, alpha=float(quality.loc[m].idxmax())) for m in ("B3", "B7")]
    save_json(
        dict(selection_split="val", plans=chosen, signature=selection["signature"]),
        folder / "selection.json",
    )
    d = cache_split(cfg, "test")
    rows = torch.arange(len(d["queries"]))
    prior = np.load(out / "test" / "ranks.npz")
    rng = np.random.default_rng(1329)
    results = []
    rr = {}
    for seed in seeds:
        for record, r in run_group(rt, d, rows, chosen, seed, keep_ranks=True):
            rr[record["method"], seed] = r
            results.append(record)
    write_frame(results, folder / "test_per_seed.csv")

    def hits(r):
        return sum((r <= k).astype(float) for k in (1, 5, 10)) / 3

    pairs = []
    image = d["positives"].numpy()
    counts = np.bincount(image)
    for plan in chosen:
        method = plan["method"]
        delta = 100 * np.mean(
            [hits(prior[f"exhaustive_B8_{s}"]) - hits(rr[method, s]) for s in seeds], axis=0
        )
        sums = np.bincount(image, weights=delta)
        boot = []
        for _ in range(10):
            indices = rng.integers(len(counts), size=(100, len(counts)))
            boot.extend(sums[indices].sum(1) / counts[indices].sum(1))
        lo, hi = np.quantile(boot, [0.025, 0.975])
        pairs.append(
            dict(
                method="B8",
                comparator=method,
                control_alpha=plan["alpha"],
                delta_mean_recall_pp=delta.mean(),
                ci_low=lo,
                ci_high=hi,
            )
        )
    write_frame(pairs, folder / "paired.csv")
    print(pd.DataFrame(results).groupby(["method", "alpha"])[["r1", "mean_recall"]].mean())
