"""Validation-only selection: hyper-parameter sweeps and independently tuned alpha controls."""

import argparse
from collections import defaultdict
import json

import numpy as np
import pandas as pd
import torch

from weightflow.io import add_config_args, config_from_args, resolve, save_json, write_csv
from weightflow.retrieval.experiment import (
    benchmark,
    bootstrap_nonempty,
    current_signature,
    defaults,
    run_group,
    signature_ok,
)
from weightflow.retrieval.features import cache_split, read_audit
from weightflow.retrieval.metrics import bootstrap_intervals, recall_hits
from weightflow.retrieval.retriever import Retriever

__all__ = ["select", "alpha_controls", "main", "controls_main"]


def select(cfg):
    """Validation-only sweeps; write ``selection.json`` (ensemble, preferred, pool)."""
    torch.set_num_threads(3)
    out = resolve(cfg["output"])
    audit = read_audit(cfg)
    rt = Retriever(cfg)
    sig = current_signature(cfg)
    d = cache_split(cfg, "val")
    if len(d["images"]) != audit["splits"]["val"]["images"]:
        raise ValueError("Cache and audit differ")
    sw = cfg["sweeps"]
    sample = torch.randperm(
        len(d["queries"]), generator=torch.Generator().manual_seed(sw["sample_seed"])
    )[: sw["validation_queries"]]
    all_rows = torch.arange(len(d["queries"]))

    def trial(stage, plans, rows, div=False):
        nonlocal rt
        path = out / "sweeps" / f"{stage}.csv"
        log = []
        if path.exists():
            df = pd.read_csv(path)
            if not all(signature_ok(s, cfg) for s in set(df["signature"])):
                raise ValueError("Existing validation sweep is from another configuration")
            return df
        groups = defaultdict(list)
        for i, p in enumerate(plans):
            groups[p["checkpoint"], p["steps"], p["solver"]].append(dict(p, trial=i))
        for (cp, _, _), values in groups.items():
            if rt.path != resolve(cp):
                rt = Retriever(cfg, cp, rt.stage)
            for seed in cfg["evaluation"]["seeds"]:
                results = run_group(rt, d, rows, values, seed, measure_diversity=div)
                for record, _ in results:
                    record.update(stage=stage, signature=sig)
                    if seed == cfg["evaluation"]["seeds"][0]:
                        record.update(
                            benchmark(
                                rt, d, rows[: cfg["evaluation"]["benchmark_queries"]], record, seed
                            )
                        )
                    log.append(record)
        write_csv(log, path)
        print(
            stage,
            pd.DataFrame(log).groupby("trial").mean_recall.mean().round(3).to_dict(),
            flush=True,
        )
        return pd.DataFrame(log)

    def choose(df, plans, eligible=None, tolerance=0.10):
        agg = df.groupby("trial").agg(
            quality=("mean_recall", "mean"), time=("end_to_end_ms", "mean")
        )
        if eligible is not None:
            agg = agg.loc[eligible]
        good = agg[agg.quality >= agg.quality.max() - tolerance]
        return plans[
            int(good.sort_values(["time", "quality"], ascending=[True, False]).index[0])
        ].copy()

    p = dict(defaults(cfg, rt.alpha), method="B8")
    initial = dict(p)
    checkpoint_trials = [
        dict(p, checkpoint=cp, alpha=a) for cp in sw["checkpoints"] for a in sw["alpha"] if a > 0
    ]
    comparison = trial("checkpoint", checkpoint_trials, sample)
    p = choose(comparison, checkpoint_trials, tolerance=0)
    for key, values in [
        ("solver", sw["solver"]),
        ("steps", sw["integration_steps"]),
        ("k", sw["num_samples"]),
        ("alpha", sw["alpha"]),
        ("aggregation", sw["aggregation"]),
    ]:
        plans = [dict(p, **{key: v}) for v in values]
        if key == "k":
            plans = [dict(v, method="B7") if v["k"] == 1 else v for v in plans]
        df = trial(key, plans, sample, div=(key == "k"))
        valid = [i for i, v in enumerate(plans) if v["alpha"] > 0 and v["method"] == "B8"]
        p = choose(df, plans, valid, tolerance=0.10 if key in ("solver", "steps", "k") else 0)
    # Confirm the tuned positive-alpha method and the starting point on all validation captions.
    plans = [p]
    if p != initial:
        plans.append(initial)
    single = dict(p, method="B7", k=1)
    clip = dict(p, method="B1", alpha=0.0)
    plans.extend([single, clip])
    df = trial("full_validation", plans, all_rows)
    final = choose(df, plans, [i for i, v in enumerate(plans) if v["method"] == "B8"], tolerance=0)
    preferred = choose(df, plans, tolerance=0)
    candidates = [dict(final, mode="two_stage", pool=m) for m in sw["candidate_pool_size"]]
    df = trial("pool", candidates, sample)
    pool = choose(df, candidates)["pool"]
    decision = dict(
        signature=sig,
        selection_split="val",
        validation_sample=len(sample),
        validation_queries=len(all_rows),
        ensemble=final,
        preferred=preferred,
        pool=pool,
        seeds=cfg["evaluation"]["seeds"],
        starting_point=initial,
    )
    save_json(decision, out / "selection.json")
    print(json.dumps(decision, indent=2), flush=True)


def alpha_controls(cfg):
    """Compare the locked ensemble with B3/B7 controls whose alpha is tuned independently."""
    torch.set_num_threads(3)
    read_audit(cfg)
    out = resolve(cfg["output"])
    selection = json.loads((out / "selection.json").read_text())
    p = selection["ensemble"]
    rt = Retriever(cfg, p["checkpoint"])
    if not signature_ok(selection["signature"], cfg):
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
    write_csv(log, folder / "validation.csv")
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
    write_csv(results, folder / "test_per_seed.csv")

    pairs = []
    image = d["positives"].numpy()
    counts = np.bincount(image)
    for plan in chosen:
        method = plan["method"]
        delta = 100 * np.mean(
            [recall_hits(prior[f"exhaustive_B8_{s}"]) - recall_hits(rr[method, s]) for s in seeds],
            axis=0,
        )
        lo, hi = bootstrap_intervals(
            delta[None], image, len(counts), rng, nonempty=bootstrap_nonempty(cfg)
        )[:, 0]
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
    write_csv(pairs, folder / "paired.csv")
    print(pd.DataFrame(results).groupby(["method", "alpha"])[["r1", "mean_recall"]].mean())


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Validation-only retrieval sweeps and configuration selection"
    )
    add_config_args(p, "configs/retrieval/retrieval.yaml")
    select(config_from_args(p.parse_args(argv)))


def controls_main(argv=None):
    p = argparse.ArgumentParser(
        description="Compare locked ensemble with independently alpha-tuned controls"
    )
    add_config_args(p, "configs/retrieval/retrieval.yaml")
    alpha_controls(config_from_args(p.parse_args(argv)))
