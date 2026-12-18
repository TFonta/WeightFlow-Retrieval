from itertools import combinations
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from src.utils.io import load_tensor


def pair_metrics(weights, functions, scores, valid, top_k):
    ranks = rankdata(scores, axis=-1)
    centered = ranks - ranks.mean(axis=-1, keepdims=True)
    lengths = np.linalg.norm(centered, axis=-1)
    # Stable sorting resolves top-k ties by the stored probe order.
    top = np.argsort(-scores, axis=-1, kind="stable")[:, :top_k]
    for i, j in combinations(np.flatnonzero(valid), 2):
        denominator = lengths[i] * lengths[j]
        yield dict(
            first=int(i),
            second=int(j),
            weight_distance=float(np.linalg.norm(weights[i] - weights[j])),
            function_distance=float(np.sqrt(np.mean((functions[i] - functions[j]) ** 2))),
            rank_spearman=float(centered[i] @ centered[j] / denominator) if denominator else np.nan,
            top_k_overlap=len(np.intersect1d(top[i], top[j])) / top_k,
        )


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def performance(frame):
    valid = frame[frame.valid]
    result = dict(
        teachers=len(frame), valid=len(valid), numerical_failure_rate=float(1 - frame.valid.mean())
    )
    if valid.empty:
        return result
    for system in ("clip", "teacher"):
        ranks = valid[system + "_rank"]
        for k in (1, 5, 10):
            result[f"{system}_recall_at_{k}"] = float((ranks <= k).mean())
        result[system + "_mean_rank"] = float(ranks.mean())
        result[system + "_median_rank"] = float(ranks.median())
    result["rank_worsened_rate"] = float((valid.teacher_rank > valid.clip_rank).mean())
    result["teacher_miss_at_1_rate"] = float((valid.teacher_rank > 1).mean())
    for col in (
        "final_training_loss",
        "clip_eval_loss",
        "eval_loss",
        "parameter_norm",
        "residual_norm",
    ):
        result[col] = float(valid[col].mean())
    return result


def analyze(path, out=None):
    path = Path(path)
    out = Path(out) if out else path.parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    header = load_tensor(path)
    cfg = header["metadata"]["config"]
    rng = np.random.default_rng(cfg["training"]["seed"])
    mask = header["teacher_valid_mask"]
    n, m = mask.shape
    # Cap plotting memory. Fit the projection using training teachers only.
    plot_keys = set()
    for val in (True, False):
        flat = (
            (mask & (header["validation_mask"] == val)[:, None])
            .flatten()
            .nonzero()
            .flatten()
            .numpy()
        )
        plot_keys.update(rng.choice(flat, min(len(flat), 1000), replace=False).tolist())
    records, pairs, resources = [], [], []
    curve_sum, curve_count = {}, {}
    points, labels = [], []
    if "weights" in header:
        source = [(0, header)]
    else:
        source = ((s["start"], load_tensor(path.parent / s["path"])) for s in header["shards"])
    top_k = cfg["evaluation"]["top_k"]
    for start, data in source:
        metrics = {k: v.numpy() for k, v in data["diagnostics"].items()}
        resources.extend(data["batch_resources"])
        for i, qid in enumerate(data["query_ids"].tolist()):
            group = "validation" if data["validation_mask"][i] else "train"
            valid = data["teacher_valid_mask"][i].numpy()
            w = data["weights"][i].numpy()
            f = metrics["probe_function"][i]
            scores = metrics["probe_clip"][i] + cfg["teacher"]["alpha"] * f
            for values in pair_metrics(w, f, scores, valid, top_k):
                pairs.append(dict(query_id=qid, partition=group, **values))
            for j in range(m):
                row = {
                    k: metrics[k][i, j].item()
                    for k in (
                        "clip_rank",
                        "teacher_rank",
                        "eval_loss",
                        "clip_eval_loss",
                        "parameter_norm",
                        "residual_norm",
                    )
                }
                curve = metrics["train_curve"][i, j]
                records.append(
                    dict(
                        query_id=qid,
                        replica=j,
                        partition=group,
                        valid=bool(valid[j]),
                        final_training_loss=float(curve[-1]),
                        **row,
                    )
                )
                if valid[j]:
                    curve_sum[group] = curve_sum.get(group, 0) + curve.astype(np.float64)
                    curve_count[group] = curve_count.get(group, 0) + 1
                if (start + i) * m + j in plot_keys:
                    points.append(w[j].copy())
                    labels.append(group)
    teachers = pd.DataFrame(records)
    diversity = pd.DataFrame(
        pairs,
        columns=[
            "query_id",
            "partition",
            "first",
            "second",
            "weight_distance",
            "function_distance",
            "rank_spearman",
            "top_k_overlap",
        ],
    )
    teachers.to_csv(out / "teachers.csv", index=False)
    diversity.to_csv(out / "teacher_pairs.csv", index=False)
    summary = dict(
        interpretation=header["metadata"]["interpretation"],
        run_id=header["metadata"]["run_id"],
        queries=n,
        replicas=m,
        optimization_seconds=sum(r["optimization_seconds"] for r in resources),
        peak_cuda_bytes=max(r["peak_cuda_bytes"] for r in resources),
        performance={g: performance(frame) for g, frame in teachers.groupby("partition")},
    )
    summary["performance"]["all"] = performance(teachers)
    summary["diversity"] = {
        k: float(diversity[k].mean()) if diversity[k].count() else None
        for k in ["weight_distance", "function_distance", "rank_spearman", "top_k_overlap"]
    }
    summary["valid_pairs"] = len(diversity)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    fig, ax = plt.subplots()
    for g, total in curve_sum.items():
        ax.plot(np.arange(1, len(total) + 1), total / curve_count[g], label=g)
    ax.set(xlabel="Optimization step", ylabel="Mean regularized training loss")
    ax.legend()
    save_figure(fig, out / "training_curves.png")

    x, groups = np.stack(points), np.array(labels)
    ref = header["reference_weights"].numpy()
    cols = rng.choice(x.shape[1], min(x.shape[1], 1024), replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].hist(x[:, cols].ravel(), bins=80)
    axes[1].hist((x[:, cols] - ref[cols]).ravel(), bins=80)
    for ax, title in zip(axes, ["Weight", "Weight minus reference"]):
        ax.set(xlabel=title, ylabel="Sampled parameter count")
    save_figure(fig, out / "weight_distributions.png")

    fig, ax = plt.subplots()
    train = x[groups == "train"]
    if min(train.shape) >= 2 and np.any(train != train[0]):
        with threadpool_limits(limits=2):
            pca = PCA(
                n_components=2, svd_solver="randomized", random_state=cfg["training"]["seed"]
            ).fit(train)
            coords = pca.transform(x)
        for group in np.unique(groups):
            ax.scatter(*coords[groups == group].T, s=6, alpha=0.5, label=group)
        ax.legend()
        ax.set(
            xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
            ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})",
        )
    else:
        ax.text(0.05, 0.5, "Insufficient training variation for a two-component projection")
    save_figure(fig, out / "weight_pca.png")

    fig, ax = plt.subplots()
    all_metrics = summary["performance"]["all"]
    ticks = np.arange(3)
    for j, system in enumerate(("clip", "teacher")):
        ax.bar(
            ticks + (j - 0.5) * 0.36,
            [all_metrics[f"{system}_recall_at_{k}"] for k in (1, 5, 10)],
            width=0.36,
            label=system.upper() if j == 0 else "Teacher",
        )
    ax.set(
        xticks=ticks,
        xticklabels=["1", "5", "10"],
        xlabel="K",
        ylabel="Oracle candidate Recall@K",
        ylim=(0, 1.05),
    )
    ax.legend()
    save_figure(fig, out / "teacher_performance.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(diversity.weight_distance, diversity.function_distance, s=5, alpha=0.25)
    axes[0].set(xlabel="Weight L2 distance", ylabel="RMS function difference")
    axes[1].scatter(diversity.rank_spearman, diversity.top_k_overlap, s=5, alpha=0.25)
    axes[1].set(xlabel="Probe ranking Spearman correlation", ylabel=f"Top-{top_k} overlap fraction")
    save_figure(fig, out / "functional_diversity.png")
    print(json.dumps(summary, indent=2))
    return summary
