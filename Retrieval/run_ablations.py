import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from collections import defaultdict
import json
import pandas as pd
import torch

from Weights_Generation.common import read_config, resolve
from Retrieval.data import cache_split, read_audit
from Retrieval.evaluation.experiment import benchmark, defaults, run_group, save_json, write_frame
from Retrieval.models.generated_retriever import Retriever
from src.utils.io import digest


def signature(cfg):
    files = [
        resolve(p)
        for p in {
            cfg["generator"]["checkpoint"],
            *cfg["sweeps"]["checkpoints"],
            cfg["data"]["stage_a"],
        }
    ]
    return digest([cfg, [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(files)]])


def run(cfg):
    torch.set_num_threads(3)
    out = resolve(cfg["output"])
    audit = read_audit(cfg)
    rt = Retriever(cfg)
    sig = signature(cfg)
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
            if set(df["signature"]) != {sig}:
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
        write_frame(log, path)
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

    p = dict(defaults(cfg), method="B8")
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Validation-only retrieval sweeps and configuration selection"
    )
    p.add_argument("--config", default="Retrieval/configs/retrieval.yaml")
    run(read_config(p.parse_args().config))
