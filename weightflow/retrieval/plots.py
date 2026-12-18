"""Retrieval figures: validation sweeps, test summaries and qualitative examples."""

import argparse
import io
import json
import textwrap
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from weightflow.io import add_config_args, config_from_args, resolve  # noqa: E402
from weightflow.retrieval.features import cache_split  # noqa: E402
from weightflow.retrieval.retriever import Retriever  # noqa: E402

__all__ = ["save", "ImageReader", "qualitative_page", "plot_results", "main"]


def save(fig, path):
    fig.tight_layout()
    for ext in (".png", ".pdf"):
        fig.savefig(path.with_suffix(ext), dpi=135, bbox_inches="tight")
    plt.close(fig)


class ImageReader:
    def __init__(self, root):
        self.root = root
        self.archive = {}

    def read(self, folder, name):
        path = self.root / folder / name
        if not path.exists():
            if folder not in self.archive:
                self.archive[folder] = zipfile.ZipFile(self.root / f"{folder}.zip")
            path = io.BytesIO(self.archive[folder].read(f"{folder}/{name}"))
        with Image.open(path) as im:
            im.thumbnail((300, 210))
            return im.convert("RGB").copy()

    def close(self):
        for archive in self.archive.values():
            archive.close()


def qualitative_page(reader, data, qi, rankings, path):
    truth = int(data["positives"][qi])
    n = 5
    fig = plt.figure(figsize=(11, 2.1 * (len(rankings) + 1)))
    grid = fig.add_gridspec(len(rankings) + 1, n)
    gt = fig.add_subplot(grid[0, 0])
    caption = fig.add_subplot(grid[0, 1:])
    axes = [
        [fig.add_subplot(grid[row, col]) for col in range(n)] for row in range(1, len(rankings) + 1)
    ]
    for ax in [gt, caption, *(a for row in axes for a in row)]:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    gt.imshow(reader.read(*data["paths"][truth]))
    gt.set_title(f"Annotated image {int(data['image_ids'][truth])}", fontsize=9)
    caption.text(
        0.02, 0.5, textwrap.fill(data["captions"][qi].strip(), 58), va="center", fontsize=13
    )
    for row, (label, scores) in enumerate(rankings):
        order = np.argsort(-scores, kind="stable")
        rank = int(np.flatnonzero(order == truth)[0]) + 1
        axes[row][0].set_ylabel(f"{label}\nGT rank {rank}", fontsize=9)
        for col, i in enumerate(order[:n]):
            ax = axes[row][col]
            ax.imshow(reader.read(*data["paths"][i]))
            ax.set_title(
                f"#{col + 1}   {scores[i]:.4f}" + ("   GT" if i == truth else ""),
                fontsize=9,
                color="darkgreen" if i == truth else "black",
            )
    save(fig, path)


def plot_results(cfg, split):
    """Validation sweep curves, test summary figures and qualitative examples."""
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


def main(argv=None):
    p = argparse.ArgumentParser(description="Plot held-out retrieval results")
    add_config_args(p, "configs/retrieval/retrieval.yaml")
    p.add_argument("--split", choices=["val", "test"], default="test")
    a = p.parse_args(argv)
    torch.set_num_threads(3)
    plot_results(config_from_args(a), a.split)
