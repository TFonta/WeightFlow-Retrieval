import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from Retrieval.data import cache_split
from Retrieval.models.generated_retriever import Retriever
from Retrieval.utils.visualization import ImageReader, qualitative_page, save
from Weights_Generation.common import read_config, resolve


def plot_results(cfg, split):
    out = resolve(cfg["output"])
    folder = out / split
    visual = folder / "figures"
    visual.mkdir(exist_ok=True)
    decision = json.loads((out / "selection.json").read_text())
    for stage, x, label in [
        ("k", "k", "Generated MLPs"),
        ("steps", "steps", "ODE integration steps"),
        ("alpha", "alpha", "Residual coefficient α"),
        ("pool", "pool", "CLIP candidates"),
    ]:
        df = pd.read_csv(out / "sweeps" / f"{stage}.csv")
        group = df.groupby(x)
        fig, ax = plt.subplots()
        for metric in ("r1", "mean_recall"):
            m = group[metric].mean()
            s = group[metric].std()
            ax.errorbar(m.index, m, yerr=s, marker="o", capsize=3, label=metric)
        if stage == "pool":
            m = group.candidate_recall.mean()
            ax.plot(m.index, m, "--", label="Candidate recall")
        ax.set(xlabel=label, ylabel="Validation recall (%)")
        ax.legend()
        save(fig, visual / f"validation_{stage}")
    summary = pd.read_csv(folder / "per_seed.csv")
    df = summary.query("subset == 'all' and mode == 'exhaustive'")
    group = df.groupby("method")
    m = group.mean_recall.mean()
    t = group.end_to_end_ms.mean()
    fig, ax = plt.subplots()
    for label in m.index:
        ax.scatter(t[label], m[label])
        ax.annotate(label, (t[label], m[label]), fontsize=8)
    ax.set(xlabel="Cached-query latency (ms/query, batched)", ylabel="Mean recall (%)")
    save(fig, visual / "accuracy_latency")
    fig, ax = plt.subplots()
    take = df[df.method.isin(["B1", "B2", "B3", "B7", "B8"])].groupby("method")
    take[["r1", "r5", "r10"]].mean().plot.bar(
        ax=ax, rot=0, yerr=take[["r1", "r5", "r10"]].std(), capsize=2
    )
    ax.set(xlabel="Method", ylabel=f"{split.capitalize()} recall (%)")
    save(fig, visual / "baseline_comparison")
    div = pd.read_csv(out / "sweeps/k.csv").dropna(subset=["spearman"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, keys in zip(axes, [["spearman", "top_k_overlap"], ["function_rms", "score_std"]]):
        div.groupby("k")[keys].mean().plot(marker="o", ax=ax)
        ax.set_xlabel("Generated MLPs")
        ax.set_ylabel("Ranking agreement" if ax == axes[0] else "Output difference")
    save(fig, visual / "ranking_diversity")
    ranks = np.load(folder / "ranks.npz")
    seeds = cfg["evaluation"]["seeds"]
    diff = np.concatenate(
        [ranks[f"exhaustive_B1_{s}"] - ranks[f"exhaustive_B8_{s}"] for s in seeds]
    )
    fig, ax = plt.subplots()
    # Explicit integer bins distinguish unchanged ranks.
    values = [
        (diff <= -100).sum(),
        ((diff > -100) & (diff <= -10)).sum(),
        ((diff > -10) & (diff < 0)).sum(),
        (diff == 0).sum(),
        ((diff > 0) & (diff < 10)).sum(),
        ((diff >= 10) & (diff < 100)).sum(),
        (diff >= 100).sum(),
    ]
    ax.bar(
        ["≤−100", "−99…−10", "−9…−1", "0", "1…9", "10…99", "≥100"],
        100 * np.array(values) / len(diff),
    )
    ax.set(xlabel="CLIP rank minus ensemble rank", ylabel="Query-seed pairs (%)")
    save(fig, visual / "positive_rank_improvements")

    p = decision["ensemble"]
    seed = seeds[0]
    cfg["generator"].update(
        checkpoint=p["checkpoint"],
        num_samples=p["k"],
        solver=p["solver"],
        integration_steps=p["steps"],
    )
    cfg["retrieval"].update(mode="exhaustive", alpha=p["alpha"], aggregation=p["aggregation"])
    rt = Retriever(cfg)
    d = cache_split(cfg, split)
    before = ranks[f"exhaustive_B1_{seed}"]
    after = ranks[f"exhaustive_B8_{seed}"]
    success = np.flatnonzero((after == 1) & (before > 1))
    failure = np.flatnonzero((after > 1) & (before == 1))
    if not len(success):
        success = np.flatnonzero(after == 1)
    if not len(failure):
        failure = np.flatnonzero(after > 1)
    reader = ImageReader(resolve(cfg["data"]["image_root"]))
    examples = []
    try:
        for label, available in [("success", success), ("failure", failure)]:
            if not len(available):
                continue
            qi = int(available[0])
            item = rt.retrieve(
                d["queries"][qi : qi + 1],
                d["query_ids"][qi : qi + 1],
                d["images"].to(rt.device),
                seed=seed,
                individual=True,
            )[0]
            clip = item["clip"][0].numpy()
            agg = item["aggregate"][0].numpy()
            members = item["members"][0].numpy()
            for page, i in enumerate(range(0, len(members), 6), 1):
                rankings = [("CLIP", clip), ("Ensemble", agg)] + [
                    (f"MLP {j + 1}", members[j]) for j in range(i, min(i + 6, len(members)))
                ]
                qualitative_page(reader, d, qi, rankings, visual / f"{label}_{page}")
            for name, scores in [
                ("CLIP", clip),
                ("Ensemble", agg),
                *[(f"MLP {i + 1}", v) for i, v in enumerate(members)],
            ]:
                order = np.argsort(-scores, kind="stable")
                for rank, index in enumerate(order[:5], 1):
                    examples.append(
                        dict(
                            example=label,
                            query_id=int(d["query_ids"][qi]),
                            caption=d["captions"][qi],
                            positive_id=int(d["image_ids"][d["positives"][qi]]),
                            method=name,
                            rank=rank,
                            image_id=int(d["image_ids"][index]),
                            score=float(scores[index]),
                            positive_rank=int(np.flatnonzero(order == int(d["positives"][qi]))[0])
                            + 1,
                        )
                    )
    finally:
        reader.close()
    pd.DataFrame(examples).to_csv(visual / "examples.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="Retrieval/configs/retrieval.yaml")
    p.add_argument("--split", choices=["val", "test"], default="test")
    a = p.parse_args()
    torch.set_num_threads(3)
    plot_results(read_config(a.config), a.split)
