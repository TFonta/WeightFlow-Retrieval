"""Evaluate the three methods on identical, query-specific candidate sets."""

import json

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Dataset_Creation_v2.src.utils.io import OUT, config, inputs, load_tensor
from src.models.parameter_spec import batched_forward
from src.models.retrieval_mlp import RetrievalMLP


def retrieval(scores, positive, valid):
    """Average over replicas, retaining one observation per caption."""
    order = scores.masked_fill(~valid[:, None], -torch.inf).argsort(
        dim=-1, descending=True, stable=True
    )
    relevant = positive[:, None].expand_as(scores).gather(-1, order)
    inverse = torch.argsort(order, dim=-1, stable=True)
    positive_ranks = (inverse + 1).to(scores.dtype).masked_fill(~positive[:, None], torch.nan)
    per_query_ranks = positive_ranks.flatten(1)
    total = positive.sum(-1, keepdim=True)
    denom = total.clamp_min(1)
    result = {}
    for k in (1, 5, 10):
        result[f"recall_{k}"] = relevant[:, :, :k].sum(-1) / denom
    ranks = torch.arange(1, 1 + scores.size(-1))
    result["map"] = ((relevant.cumsum(-1) / ranks) * relevant).sum(-1) / denom
    result["mean_positive_rank"] = torch.nanmean(per_query_ranks, dim=1)
    result["median_positive_rank"] = torch.nanmedian(per_query_ranks, dim=1).values
    result = {
        k: (v.mean(1) if v.ndim == 2 else v).masked_fill(total[:, 0] == 0, torch.nan).numpy()
        for k, v in result.items()
    }
    return result, positive_ranks[torch.isfinite(positive_ranks)].cpu().numpy()


def diversity(weights, raw, combined, alpha):
    n, m, _ = weights.shape
    stats = {}
    if m < 2:
        return stats
    i, j = torch.triu_indices(m, m, offset=1)
    stats["weight_l2"] = (weights[:, i] - weights[:, j]).norm(dim=-1).mean(-1)
    for label, values in (("raw", raw), ("combined", combined)):
        stats[label + "_function_rms"] = (
            (values[:, i] - values[:, j]).square().mean(-1).sqrt().mean(-1)
        )
        top = values.argsort(dim=-1, descending=True, stable=True)[:, :, :10]
        stats[label + "_top10_overlap"] = (
            (top[:, i, :, None] == top[:, j, None, :]).any(-1).float().mean((1, 2))
        )
    torch.testing.assert_close(
        stats["combined_function_rms"], alpha * stats["raw_function_rms"], rtol=1e-4, atol=1e-7
    )
    return {k: v.numpy() for k, v in stats.items()}


def paired_cluster_bootstrap(df, methods, metrics, seed=42, samples=2000):
    indexed = df.set_index(["image_id", "query_id", "method"]).sort_index()
    rng = np.random.default_rng(seed)
    report = {}
    for control in methods:
        delta = (indexed.xs("semantic", level="method") - indexed.xs(control, level="method"))[
            metrics
        ].dropna()
        if delta.empty:
            continue
        grouped = delta.groupby(level="image_id", sort=False)
        sums = grouped.sum().to_numpy()
        counts = grouped.size().to_numpy()
        boot = np.empty((samples, len(metrics)))
        for i in range(samples):
            draw = rng.integers(len(counts), size=len(counts))
            boot[i] = sums[draw].sum(0) / counts[draw].sum()
        report[control] = {
            metric: {
                "delta": float(delta[metric].mean()),
                "ci95": np.quantile(boot[:, i], [0.025, 0.975]).tolist(),
            }
            for i, metric in enumerate(metrics)
        }
    return report


def save_plots(mean, output):
    method_labels = {
        "clip": "Frozen CLIP",
        "single": "Matched single",
        "semantic": "Multi-positive",
    }
    methods = [method for method in ("clip", "single", "semantic") if method in mean.index]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, title, columns in (
        (
            axes[0],
            "Oracle: original annotated positive",
            ["oracle_recall_1", "oracle_recall_5", "oracle_recall_10"],
        ),
        (
            axes[1],
            "Held-out pseudo-positive retrieval",
            ["heldout_recall_1", "heldout_recall_5", "heldout_recall_10", "heldout_map"],
        ),
    ):
        x = np.arange(len(columns))
        width = 0.8 / len(methods)
        for i, method in enumerate(methods):
            ax.bar(
                x + (i - (len(methods) - 1) / 2) * width,
                mean.loc[method, columns],
                width,
                label=method_labels[method],
            )
        ax.set_xticks(
            x, [column.replace("oracle_", "").replace("heldout_", "") for column in columns]
        )
        ax.set_ylim(0, 1)
        ax.set_ylabel("Score")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    if len(methods) > 1:
        axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(output / "retrieval_comparison.png", dpi=180)
    plt.close(fig)

    names = [method for method in ("single", "semantic") if method in mean.index]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), constrained_layout=True)
    for ax, title, columns in (
        (axes[0], "Weight-space L2", ["weight_l2"]),
        (axes[1], "Function-space RMS", ["raw_function_rms", "combined_function_rms"]),
        (axes[2], "Within-query top-10 overlap", ["raw_top10_overlap", "combined_top10_overlap"]),
    ):
        x = np.arange(len(columns))
        width = 0.8 / len(names)
        for i, method in enumerate(names):
            ax.bar(
                x + (i - (len(names) - 1) / 2) * width,
                mean.loc[method, columns],
                width,
                label=method_labels[method],
            )
        ax.set_xticks(
            x,
            [
                column.replace("raw_", "raw ").replace("combined_", "CLIP + teacher ")
                for column in columns
            ],
        )
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[2].set_ylim(0, 1)
    if len(names) > 1:
        axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(output / "teacher_diversity.png", dpi=180)
    plt.close(fig)


@torch.inference_mode()
def analyze(cfg):
    f, original, sig = inputs(cfg)
    h = load_tensor(OUT / "manifest.pt")
    if h["metadata"]["run_id"] != sig:
        raise ValueError("Incompatible manifest")
    c = h["metadata"]["config"]
    model = RetrievalMLP(f["image_embeddings"].size(1), c["teacher"]["hidden_dims"])
    alpha = c["teacher"]["alpha"]
    id_map = {v: i for i, v in enumerate(f["image_ids"].tolist())}

    def images(ids):
        return f["image_embeddings"][torch.tensor([[id_map[v] for v in group] for group in ids])]

    probe = images([h["probe_image_ids"].tolist()])[0]
    frames = []
    methods = (
        ("clip", "single", "semantic")
        if all("baseline_weights" in load_tensor(OUT / entry["path"]) for entry in h["shards"][:1])
        else ("clip", "semantic")
    )
    rank_samples = {method: {"oracle": [], "heldout": []} for method in methods}
    for shard_index, entry in enumerate(h["shards"]):
        if shard_index % 200 == 0:
            print(f"Analyzing shard {shard_index + 1}/{len(h['shards'])}", flush=True)
        s = load_tensor(OUT / entry["path"])
        q = s["query_embeddings"]
        n, m, _ = s["weights"].shape
        if s["parameter_spec"] != h["parameter_spec"]:
            raise ValueError(f"Parameter specification mismatch in {entry['path']}")
        if not torch.isfinite(s["weights"]).all() or (
            "baseline_weights" in s and not torch.isfinite(s["baseline_weights"]).all()
        ):
            raise ValueError(f"Nonfinite teacher parameters in {entry['path']}")
        torch.testing.assert_close(
            s["weight_residuals"], s["weights"] - h["reference_weights"], rtol=0, atol=0
        )
        negatives = s["evaluation_negative_ids"].tolist()
        seen = s["positive_image_ids"]
        held = s["heldout_positive_ids"]
        ids = [neg + [pos[0]] + hh for neg, pos, hh in zip(negatives, seen, held)]
        width = max(map(len, ids))
        valid = torch.arange(width)[None, :] < torch.tensor(list(map(len, ids)))[:, None]
        primary = torch.arange(width)[None, :] == torch.tensor(list(map(len, negatives)))[:, None]
        test = valid & (
            torch.arange(width)[None, :] > torch.tensor(list(map(len, negatives)))[:, None]
        )
        for neg, p, hh, semantic in zip(
            negatives, seen, held, s["semantic_positive_ids"], strict=True
        ):
            assert not (set(neg) & (set(p) | set(hh)) or set(p) & set(hh))
            assert set(p) | set(hh) == set(semantic)
            assert set(p).isdisjoint(hh)
        z = images([v + [v[0]] * (width - len(v)) for v in ids])
        clip = (z @ q[:, :, None]).transpose(1, 2)
        probe_clip = q @ probe.T
        for method in methods:
            metrics = {}
            if method == "clip":
                scores = clip
            else:
                w = s["weights"] if method == "semantic" else s["baseline_weights"]

                def forward(candidates):
                    parts = []
                    for i in range(0, n, 16):
                        block = w[i : i + 16]
                        x = candidates[i : i + 16, None].expand(-1, m, -1, -1).flatten(0, 1)
                        parts.append(
                            batched_forward(
                                model, h["parameter_spec"], block.flatten(0, 1), x
                            ).reshape(len(block), m, -1)
                        )
                    return torch.cat(parts)

                scores = clip + alpha * forward(z)
                raw = forward(probe.expand(n, -1, -1))
                metrics.update(diversity(w, raw, probe_clip[:, None] + alpha * raw, alpha))
                metrics["residual_norm"] = (w - h["reference_weights"]).norm(dim=-1).mean(1).numpy()
                weights = s["training_confidences"]
                metrics["effective_positives"] = [
                    1 / np.square(v).sum() if method == "semantic" else 1.0 for v in weights
                ]
            for label, pos, mask in (
                ("oracle", primary, valid & ~test),
                ("heldout", test, valid & ~primary),
            ):
                values, ranks = retrieval(scores, pos, mask)
                metrics.update({label + "_" + k: v for k, v in values.items()})
                rank_samples[method][label].append(ranks)
            frames.append(
                pd.DataFrame(
                    dict(
                        query_id=s["query_ids"].tolist(),
                        image_id=s["associated_image_ids"].tolist(),
                        method=method,
                        **metrics,
                    )
                )
            )
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT / "per_query.csv", index=False)
    mean = df.drop(columns=["query_id", "image_id"]).groupby("method").mean()
    mean.to_csv(OUT / "comparison.csv")
    metric_rows = []
    for method, group in df.groupby("method"):
        for metric in group.columns.difference(["query_id", "image_id", "method"]):
            values = group[metric].dropna()
            metric_rows.append(
                dict(
                    method=method,
                    metric=metric,
                    mean=float(values.mean()) if len(values) else None,
                    median=float(values.median()) if len(values) else None,
                    std=float(values.std(ddof=1)) if len(values) > 1 else None,
                    query_count=int(len(values)),
                )
            )
    pd.DataFrame(metric_rows).sort_values(["metric", "method"]).to_csv(
        OUT / "final_metrics.csv", index=False
    )
    save_plots(mean, OUT)
    paired_metrics = [
        *(f"oracle_recall_{k}" for k in (1, 5, 10)),
        *(f"heldout_recall_{k}" for k in (1, 5, 10)),
        "heldout_map",
        "heldout_mean_positive_rank",
    ]
    print("Computing paired confidence intervals...", flush=True)
    report = dict(
        run_id=sig,
        configuration=cfg,
        queries=len(h["query_ids"]),
        valid_teachers=int(h["teacher_valid_mask"].sum()),
        queries_with_holdout=sum(bool(g) for g in h["heldout_positive_ids"]),
        heldout_positive_assignments=sum(map(len, h["heldout_positive_ids"])),
        normalization_training_teachers=h["normalization"]["count"],
        rank_summary={
            method: {
                label: {
                    "mean": float(np.concatenate(chunks).mean()),
                    "median": float(np.median(np.concatenate(chunks))),
                    "assignments": int(len(np.concatenate(chunks))),
                }
                for label, chunks in values.items()
            }
            for method, values in rank_samples.items()
        },
        matched_controls_included="single" in methods,
        paired=paired_cluster_bootstrap(
            df, tuple(method for method in methods if method != "semantic"), paired_metrics
        ),
    )
    (OUT / "analysis.json").write_text(json.dumps(report, indent=2))
    print(mean.T.to_string())


def main():
    torch.set_num_threads(4)
    analyze(config())
