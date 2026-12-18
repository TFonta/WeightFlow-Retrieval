"""Paired full-scale comparison of original and semantic Stage A/B pipelines."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from Retrieval.evaluation.comparison import paired_intervals, per_query_values as per_query_values
from Retrieval.evaluation.protocol import plan_for
from Retrieval.data import Encoder, cache_split, read_audit
from Retrieval.evaluation.experiment import benchmark, run_group, save_json, write_frame
from Retrieval.evaluation.metrics import metrics
from Retrieval.models.generated_retriever import Retriever
from Retrieval.evaluation.protocol import signature
from Weights_Generation.common import read_config, resolve


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_CONFIG = ROOT / "Retrieval/configs/retrieval.yaml"
SEMANTIC_CONFIG = ROOT / "Retrieval/configs/semantic_full.yaml"
ORIGINAL_OUT = ROOT / "Retrieval/outputs/experiment"


def load_json(path):
    return json.loads(path.read_text())


def selection_record(selection, method):
    chosen = dict(selection["ensemble"])
    if method == "B7" and selection["preferred"].get("method") == "B7":
        chosen.update(selection["preferred"])
    chosen["method"] = method
    chosen["k"] = 1 if method in ("B3", "B7") else selection["ensemble"]["k"]
    return chosen


def cached_result(method, plan, seed, selection, protocol, rank_store, frame):
    actual = selection_record(protocol["selection"], method)
    if any(
        plan.get(key) != actual.get(key)
        for key in ("checkpoint", "k", "steps", "solver", "aggregation", "mode", "pool")
    ):
        return None
    if method != "B1" and not np.isclose(plan["alpha"], actual["alpha"]):
        return None
    key = f"exhaustive_{method}_{seed}"
    if key not in rank_store:
        return None
    rows = frame[
        (frame["subset"] == "all")
        & (frame["method"] == method)
        & (frame["seed"] == seed)
        & (frame["mode"] == actual["mode"])
        & np.isclose(frame["alpha"], actual["alpha"])
    ]
    if len(rows) != 1:
        return None
    return rows.iloc[0].to_dict(), rank_store[key]


def evaluate_pipeline(model, cfg, selection, alpha_selection, split_data, unseen, out):
    seeds = cfg["evaluation"]["seeds"]
    if alpha_selection.get("signature") != selection.get("signature"):
        raise ValueError(f"{model} independently tuned alphas are stale")
    base = selection["ensemble"]
    fixed_alpha = float(load_json(ORIGINAL_OUT / "selection.json")["ensemble"]["alpha"])
    tuned_alpha = {
        "B3": float(alpha_selection["plans"][0]["alpha"]),
        "B7": float(alpha_selection["plans"][1]["alpha"]),
        "B8": float(base["alpha"]),
    }
    plans_by_name = {}
    for method in ("B3", "B7", "B8"):
        plans_by_name[f"{model}_{method}_historical_alpha"] = plan_for(base, method, fixed_alpha)
        plans_by_name[f"{model}_{method}_validation_tuned"] = plan_for(
            base, method, tuned_alpha[method]
        )

    rank_store = {}
    records = []
    missing = []
    main_ranks = np.load(out / "test/ranks.npz")
    main_protocol = load_json(out / "test/protocol.json")
    main_frame = pd.read_csv(out / "test/per_seed.csv")
    if main_protocol.get("selection", {}).get("signature") != signature(cfg):
        raise ValueError(f"{model} test results use a stale validation selection")
    if (
        len(split_data["queries"]) != main_protocol.get("queries")
        or not np.array_equal(main_ranks["query_ids"], split_data["query_ids"].numpy())
        or not np.array_equal(main_ranks["positives"], split_data["positives"].numpy())
    ):
        raise ValueError(f"{model} cached test ranks do not match the current query order")
    if model == "original":
        for seed in seeds:
            key = f"exhaustive_B1_{seed}"
            rank_store["CLIP", seed] = main_ranks[key]
            row = (
                main_frame[
                    (main_frame["subset"] == "all")
                    & (main_frame["method"] == "B1")
                    & (main_frame["seed"] == seed)
                ]
                .iloc[0]
                .to_dict()
            )
            row.update(comparison_name="CLIP", model="frozen", regime="baseline")
            records.append(row)
    else:
        for seed in seeds:
            rank_store["CLIP", seed] = main_ranks[f"exhaustive_B1_{seed}"]

    for name, plan in plans_by_name.items():
        for seed in seeds:
            cached = cached_result(
                plan["method"], plan, seed, selection, main_protocol, main_ranks, main_frame
            )
            if cached is None:
                missing.append((name, plan, seed))
                continue
            row, rank = cached
            row.update(
                comparison_name=name,
                model=model,
                regime=name.rsplit("_", 1)[-1],
            )
            records.append(row)
            rank_store[name, seed] = rank

    if missing:
        torch.set_num_threads(3)
        rt = Retriever(cfg, base["checkpoint"])
        data = split_data
        rows = torch.arange(len(data["queries"]))
        encoder = Encoder(rt.encoder, rt.device)
        plans = []
        seen = set()
        for _, plan, _ in missing:
            key = (plan["method"], plan["alpha"])
            if key not in seen:
                plans.append(plan)
                seen.add(key)
        for seed in seeds:
            for record, rank in run_group(
                rt, data, rows, plans, seed, measure_diversity=True, keep_ranks=True
            ):
                record.update(
                    benchmark(
                        rt,
                        data,
                        rows[: cfg["evaluation"]["benchmark_queries"]],
                        record,
                        seed,
                        encoder,
                    )
                )
                matching = [
                    name
                    for name, plan in plans_by_name.items()
                    if plan["method"] == record["method"]
                    and np.isclose(plan["alpha"], record["alpha"])
                ]
                for name in matching:
                    row = dict(record)
                    row.update(
                        comparison_name=name,
                        model=model,
                        regime=name.rsplit("_", 1)[-1],
                    )
                    records.append(row)
                    rank_store[name, seed] = rank

    unseen_indices = np.flatnonzero(unseen)
    unseen_records = []
    for record in records:
        name = record["comparison_name"]
        method = record["method"]
        seed = int(record["seed"])
        key = ("CLIP" if name == "CLIP" else name, seed)
        rank = rank_store[key]
        if name != "CLIP":
            record["subset"] = "all"
        unseen_records.append(
            dict(
                comparison_name=name,
                model=record["model"],
                method=method,
                regime=record["regime"],
                alpha=record["alpha"],
                seed=seed,
                subset="unseen_text",
                **metrics(rank[unseen_indices]),
            )
        )
    records.extend(unseen_records)
    return records, rank_store


def run():
    torch.set_num_threads(3)
    original_cfg = read_config(ORIGINAL_CONFIG)
    semantic_cfg = read_config(SEMANTIC_CONFIG)
    if original_cfg["evaluation"]["seeds"] != semantic_cfg["evaluation"]["seeds"]:
        raise ValueError("Original and semantic evaluations use different seeds")
    original_out = resolve(original_cfg["output"])
    semantic_out = resolve(semantic_cfg["output"])
    out = semantic_out / "comparison"
    out.mkdir(parents=True, exist_ok=True)

    original_audit = read_audit(original_cfg)
    semantic_audit = read_audit(semantic_cfg)
    original_selection = load_json(original_out / "selection.json")
    semantic_selection = load_json(semantic_out / "selection.json")
    original_alpha_selection = load_json(original_out / "independent_alpha/selection.json")
    semantic_alpha_selection = load_json(semantic_out / "independent_alpha/selection.json")
    data_original = cache_split(original_cfg, "test")
    data_semantic = cache_split(semantic_cfg, "test")
    if not torch.equal(data_original["query_ids"], data_semantic["query_ids"]):
        raise ValueError("Original and semantic test query IDs differ")
    if not torch.equal(data_original["positives"], data_semantic["positives"]):
        raise ValueError("Original and semantic positive-image annotations differ")
    if not torch.equal(data_original["images"], data_semantic["images"]):
        raise ValueError("Original and semantic test galleries differ")
    repeated = semantic_audit["splits"]["test"]["repeated_training_text_query_ids"]
    unseen = ~np.isin(data_semantic["query_ids"].numpy(), repeated)

    original_records, original_ranks = evaluate_pipeline(
        "original",
        original_cfg,
        original_selection,
        original_alpha_selection,
        data_original,
        unseen,
        original_out,
    )
    semantic_records, semantic_ranks = evaluate_pipeline(
        "semantic",
        semantic_cfg,
        semantic_selection,
        semantic_alpha_selection,
        data_semantic,
        unseen,
        semantic_out,
    )
    for seed in semantic_cfg["evaluation"]["seeds"]:
        if not np.array_equal(original_ranks["CLIP", seed], semantic_ranks["CLIP", seed]):
            raise ValueError("Frozen CLIP ranks differ between the two evaluation pipelines")
    records = original_records + semantic_records
    frame = pd.DataFrame(records)
    write_frame(records, out / "per_seed.csv")

    metric_columns = [
        "r1",
        "r5",
        "r10",
        "mean_recall",
        "mrr",
        "median_rank",
        "mean_rank",
        "generation_ms",
        "scoring_ms",
        "end_to_end_ms",
        "spearman",
        "top_k_overlap",
        "function_rms",
        "score_std",
    ]
    summary = frame.groupby(["subset", "comparison_name", "model", "method", "regime", "alpha"])[
        [column for column in metric_columns if column in frame]
    ].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.reset_index().to_csv(out / "summary.csv", index=False)

    seeds = semantic_cfg["evaluation"]["seeds"]
    ranks = {**original_ranks, **semantic_ranks}
    for record in frame[frame["comparison_name"] == "CLIP"].itertuples():
        ranks["CLIP", int(record.seed)] = np.load(original_out / "test/ranks.npz")[
            f"exhaustive_B1_{int(record.seed)}"
        ]
    comparisons = [
        ("semantic_B8_historical_alpha", "original_B8_historical_alpha"),
        ("semantic_B8_validation_tuned", "original_B8_validation_tuned"),
        ("semantic_B3_historical_alpha", "original_B3_historical_alpha"),
        ("semantic_B3_validation_tuned", "original_B3_validation_tuned"),
        ("semantic_B7_historical_alpha", "original_B7_historical_alpha"),
        ("semantic_B7_validation_tuned", "original_B7_validation_tuned"),
        ("semantic_B8_validation_tuned", "semantic_B3_validation_tuned"),
        ("semantic_B8_validation_tuned", "CLIP"),
    ]
    intervals = paired_intervals(
        ranks,
        data_semantic["positives"].numpy(),
        len(data_semantic["images"]),
        comparisons,
        seeds,
    )
    intervals.extend(
        paired_intervals(
            ranks,
            data_semantic["positives"].numpy(),
            len(data_semantic["images"]),
            comparisons,
            seeds,
            mask=unseen,
            subset="unseen_text",
        )
    )
    write_frame(intervals, out / "paired_comparisons.csv")
    rank_data = dict(
        query_ids=data_semantic["query_ids"].numpy(),
        positives=data_semantic["positives"].numpy(),
        unseen=unseen,
    )
    for (name, seed), values in ranks.items():
        rank_data[f"{name}_{seed}"] = values
    np.savez_compressed(out / "ranks.npz", **rank_data)

    all_summary = summary.reset_index()
    all_summary = all_summary[all_summary["subset"] == "all"].reset_index(drop=True)
    labels = all_summary["comparison_name"].tolist()
    display = ["Frozen CLIP" if name == "CLIP" else name.replace("_", " ") for name in labels]
    values = all_summary
    fig, axes = plt.subplots(1, 2, figsize=(16, max(6, len(values) * 0.38)))
    for ax, metric, title in zip(
        axes, ("r1_mean", "mean_recall_mean"), ("Recall@1 (%)", "Mean recall (%)")
    ):
        ax.barh(display, values[metric], color="#4169a1")
        ax.set_title(title)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=180)
    plt.close(fig)

    save_json(
        dict(
            status="passed",
            test_results_previously_examined=True,
            test_comparison_is_historical_comparative_benchmark=True,
            queries=len(data_semantic["queries"]),
            unseen_text_queries=int(unseen.sum()),
            images=len(data_semantic["images"]),
            seeds=seeds,
            original_signature=signature(original_cfg),
            semantic_signature=signature(semantic_cfg),
            original_alpha=float(original_selection["ensemble"]["alpha"]),
            semantic_alpha=float(semantic_selection["ensemble"]["alpha"]),
            original_independent_alpha=original_alpha_selection["plans"],
            semantic_independent_alpha=semantic_alpha_selection["plans"],
            audit_splits={
                "original": original_audit["splits"],
                "semantic": semantic_audit["splits"],
            },
            paired_ci="Image-clustered bootstrap; rank outcomes averaged across seeds before resampling.",
            comparison_count=len(intervals),
        ),
        out / "comparison.json",
    )
    print(f"Saved paired comparison to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()
