"""Held-out evaluation: B1-B9 on one split, and the baseline/semantic comparison mode."""

import argparse
from collections import defaultdict
import json

import numpy as np
import pandas as pd
import torch

from weightflow.io import (
    add_config_args,
    config_from_args,
    load_tensor,
    locate,
    read_config,
    resolve,
    save_json,
    write_csv,
)
from weightflow.retrieval.experiment import (
    benchmark,
    bootstrap_nonempty,
    current_signature,
    defaults,
    plan_for,
    run_group,
    signature_ok,
)
from weightflow.retrieval.features import Encoder, audit as audit_splits, cache_split, read_audit
from weightflow.retrieval.metrics import bootstrap_intervals, metrics, paired_intervals, recall_hits
from weightflow.retrieval.retriever import Retriever, resolved_alpha

__all__ = ["evaluate", "compare", "cluster_comparisons", "main"]

NUMBER_WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}


def cluster_comparisons(store, data, seeds, proposal, nonempty=False):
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

            delta = 100 * (recall_hits(new) - recall_hits(old)).mean(0)
            lo, hi = bootstrap_intervals(
                delta[None], image, len(counts), rng, nonempty=nonempty
            )[:, 0]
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
    stage = load_tensor(resolve(cfg["data"]["stage_a"]))
    selection_path = out / "selection.json"
    if selection_path.exists():
        decision = json.loads(selection_path.read_text())
        if not signature_ok(decision["signature"], cfg):
            raise ValueError(
                "Validation selection does not match the current configuration/checkpoints"
            )
        ensemble = decision["ensemble"]
    elif split == "test":
        raise ValueError("Run validation ablations before evaluating test")
    else:
        ensemble = dict(defaults(cfg, resolved_alpha(cfg, stage)), method="B8")
        decision = dict(ensemble=ensemble, preferred=ensemble, pool=ensemble["pool"])
    rt = Retriever(cfg, ensemble["checkpoint"], stage)
    d = cache_split(cfg, split)
    rows = torch.arange(len(d["queries"]))
    seeds = cfg["evaluation"]["seeds"]
    unseen = ~np.isin(
        d["query_ids"].numpy(), audit["splits"][split]["repeated_training_text_query_ids"]
    )
    encoder = Encoder(rt.encoder, rt.device, rt.clip_cache)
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
            write_csv(records, folder / "per_seed.csv")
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
    write_csv(records, folder / "per_seed.csv")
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
    write_csv(
        cluster_comparisons(
            store, d, seeds, decision["preferred"]["method"], bootstrap_nonempty(cfg)
        ),
        folder / "paired.csv",
    )
    save_json(
        dict(
            split=split,
            queries=len(rows),
            unseen_text_queries=int(unseen.sum()),
            images=len(d["images"]),
            selection=decision,
            skipped_baselines=sorted(set(skipped)),
            bootstrap="nonempty" if bootstrap_nonempty(cfg) else "legacy",
        ),
        folder / "protocol.json",
    )
    print(summary.loc[("all", "exhaustive"), ["r1_mean", "mean_recall_mean", "mrr_mean"]])


def read(path):
    return json.loads(path.read_text())


def compare(cfg, orig):
    """Compare the semantic generator (``cfg``) with the baseline one (``orig``), seven methods.

    Residual strengths of B3/B7/B8 are tuned on validation for ``cfg`` and locked in
    ``<output>/comparison/selection.json``; the baseline keeps its own validation choices.
    """
    torch.set_num_threads(3)
    nonempty = bootstrap_nonempty(cfg)
    old = resolve(orig["output"])
    out = resolve(cfg["output"]) / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    history = read(old / "selection.json")
    original_plans = read(old / "independent_alpha/selection.json")["plans"] + [history["ensemble"]]
    if [p["method"] for p in original_plans[:2]] != ["B3", "B7"]:
        raise ValueError("independent_alpha/selection.json must list the B3 and B7 plans first")
    semantic = Retriever(cfg)
    original = Retriever(orig, history["ensemble"]["checkpoint"])
    seeds = cfg["evaluation"]["seeds"]
    assert seeds == history["seeds"] and signature_ok(history["signature"], orig)
    sig = current_signature(cfg)
    audits = {}
    for name, conf in (("original", orig), ("semantic", cfg)):
        path = out / (name + "_audit")
        audits[name] = audit_splits(dict(conf, output=str(path)))
    # The shared source cache includes restval. Check the actual FAISS gallery
    # rows belonging to the train-only run as well as that larger cache.
    mining = load_tensor(resolve(cfg["data"]["stage_a"]).with_name("neighbors.pt"))
    source = load_tensor(
        resolve(semantic.stage["metadata"]["semantic_configuration"]["dataset"]["features"])
    )
    actual_images = set(source["image_ids"][mining["gallery"]].tolist())
    with resolve(cfg["data"]["annotations"]).open() as stream:
        train_images = {r["cocoid"] for r in json.load(stream)["images"] if r["split"] == "train"}
    if actual_images != train_images or not torch.equal(
        source["caption_ids"][mining["selected"]], semantic.stage["query_ids"]
    ):
        raise ValueError("Semantic mining gallery or query IDs differ from train-only protocol")
    save_json(
        dict(
            training_gallery_images=len(actual_images),
            included_restval_images=0,
            training_captions=len(mining["selected"]),
        ),
        out / "semantic_audit" / "mining_gallery.json",
    )
    del mining, source
    locked = dict(history["ensemble"], checkpoint=cfg["generator"]["checkpoint"])
    generator = cfg["generator"]
    if (locked["k"], locked["steps"], locked["solver"], locked["aggregation"]) != (
        generator["num_samples"],
        generator["integration_steps"],
        generator["solver"],
        cfg["retrieval"]["aggregation"],
    ):
        raise ValueError("The semantic config must use the baseline's locked ensemble settings")
    select_file = out / "selection.json"
    if select_file.exists():
        selection = read(select_file)
        if not signature_ok(selection["signature"], cfg):
            raise ValueError("Incompatible alpha lock")
    else:
        d = cache_split(cfg, "val")
        trials = [
            plan_for(locked, m, a) for m in ("B3", "B7", "B8") for a in cfg["sweeps"]["alpha"]
        ]
        tuning = []
        for seed in seeds:
            tuning.extend(
                r for r, _ in run_group(semantic, d, torch.arange(len(d["queries"])), trials, seed)
            )
        write_csv(tuning, out / "validation_alpha.csv")
        quality = pd.DataFrame(tuning).groupby(["method", "alpha"]).mean_recall.mean()
        selection = dict(
            signature=sig,
            split="val",
            plans=[plan_for(locked, m, quality[m].idxmax()) for m in ("B3", "B7", "B8")],
        )
        save_json(selection, select_file)
    plans = selection["plans"]
    tables = []
    intervals = []
    encoder = Encoder(semantic.encoder, semantic.device, semantic.clip_cache)
    sizes = {}
    for split in ("val", "test"):
        d = cache_split(cfg, split)
        sizes[split] = (len(d["queries"]), len(d["images"]))
        cached = np.load(old / split / "ranks.npz")
        assert np.array_equal(d["query_ids"], cached["query_ids"]) and np.array_equal(
            d["positives"], cached["positives"]
        )
        assert read(old / split / "protocol.json")["selection"] == history
        historic = pd.read_csv(old / split / "per_seed.csv").query(
            "subset=='all' and mode=='exhaustive'"
        )
        if split == "test":
            auditrows = pd.read_csv(old / "independent_alpha/test_per_seed.csv")
        repeats = set()
        for a in audits.values():
            repeats.update(a["splits"][split]["repeated_training_text_query_ids"])
        unseen = ~np.isin(d["query_ids"].numpy(), list(repeats))
        ranks = {}
        for seed in seeds:
            path = out / f"{split}_{seed}.npz"
            timer = out / f"{split}_{seed}.csv"
            if path.exists() and timer.exists():
                times = pd.read_csv(timer)
                if not all(signature_ok(s, cfg) for s in set(times.signature)):
                    raise ValueError("Stale comparison ranks")
                with np.load(path) as arr:
                    rr = {k: arr[k] for k in arr.files}
            else:
                rr = {}
                times = []

                def record(name, r, measured):
                    rr[name] = r
                    times.append(
                        dict(
                            name=name,
                            seed=seed,
                            signature=sig,
                            **{
                                k: measured[k]
                                for k in (
                                    "generation_ms",
                                    "scoring_ms",
                                    "end_to_end_ms",
                                    "raw_end_to_end_ms",
                                )
                            },
                        )
                    )

                for name, method in (("CLIP", "B1"), ("original_B8", "B8")):
                    measured = historic[(historic.method == method) & (historic.seed == seed)].iloc[
                        0
                    ]
                    record(name, cached[f"exhaustive_{method}_{seed}"], measured)
                rows = torch.arange(len(d["queries"]))
                for prefix, rt, choices in (
                    ("original", original, original_plans[:2]),
                    ("semantic", semantic, plans),
                ):
                    for result, r in run_group(rt, d, rows, choices, seed, keep_ranks=True):
                        if prefix == "original" and split == "test":
                            known = auditrows[
                                (auditrows.method == result["method"]) & (auditrows.seed == seed)
                            ].iloc[0]
                            np.testing.assert_allclose(
                                result["mean_recall"], known.mean_recall, atol=0.01
                            )
                        measured = benchmark(
                            rt,
                            d,
                            rows[: cfg["evaluation"]["benchmark_queries"]],
                            result,
                            seed,
                            encoder,
                        )
                        record(prefix + "_" + result["method"], r, measured)
                np.savez_compressed(path, **rr)
                write_csv(times, timer)
                times = pd.DataFrame(times)
            for name, r in rr.items():
                ranks[name, seed] = r
                for subset, mask in (("all", np.ones(len(r), bool)), ("unseen_text", unseen)):
                    t = times[times.name == name].iloc[0].to_dict() if subset == "all" else {}
                    tables.append(
                        dict(
                            t, split=split, subset=subset, name=name, seed=seed, **metrics(r[mask])
                        )
                    )
        pairs = [("semantic_" + m, "original_" + m) for m in ("B3", "B7", "B8")] + [
            ("semantic_B8", "semantic_B3"),
            ("semantic_B8", "CLIP"),
        ]
        for subset, mask in (("all", None), ("unseen_text", unseen)):
            for row in paired_intervals(
                ranks,
                d["positives"].numpy(),
                len(d["images"]),
                pairs,
                seeds,
                mask=mask,
                subset=subset,
                nonempty=nonempty,
            ):
                intervals.append(dict(row, split=split))
    write_csv(tables, out / "per_seed.csv")
    write_csv(intervals, out / "paired_comparisons.csv")
    summary = (
        pd.DataFrame(tables)
        .drop(columns=["signature", "seed"])
        .groupby(["split", "subset", "name"])
        .mean()
        .reset_index()
    )
    summary.to_csv(out / "summary.csv", index=False)
    test = summary.query("split=='test' and subset=='all'").set_index("name")
    lines = [
        "# COCO semantic teacher retrieval comparison",
        "",
        f"{NUMBER_WORDS.get(len(seeds), len(seeds))}-seed exhaustive text-to-image retrieval on {sizes['test'][0]:,} test captions against {sizes['test'][1]:,} images. Alpha was selected on validation. The common unseen-text subset excludes normalized captions encountered by either generator.",
        "",
        "| Method | R@1 | R@5 | R@10 | Mean recall | Mean rank | Median rank | MRR | Cached ms/query |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in test.iterrows():
        lines.append(
            "| "
            + name
            + " | "
            + " | ".join(
                f"{row[k]:.4f}"
                for k in (
                    "r1",
                    "r5",
                    "r10",
                    "mean_recall",
                    "mean_rank",
                    "median_rank",
                    "mrr",
                    "end_to_end_ms",
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            f"The original single-positive teacher corpus contains {len(original.stage['query_ids']):,} captions. The new train-only semantic teacher corpus contains {len(semantic.stage['query_ids']):,}. The two Stage B fits apply their own training eligibility masks. This comparison cannot isolate semantic supervision from the corpus change.",
            "",
            "B3 is the fixed mean-teacher MLP, B7 uses one generated MLP and B8 aggregates eight. Latencies are warm batch-throughput measurements.",
        ]
    )
    for model, report in audits.items():
        lines.append(
            f"\nThe {model} flow trained on {report['stage_b_training_queries']:,} eligible captions "
            f"and {report['stage_b_training_teachers']:,} teachers. The audit found "
            f"{report['splits']['test']['stage_a_image_overlap']} overlapping test image IDs and "
            f"{report['splits']['test']['stage_a_caption_id_overlap']} overlapping test caption IDs."
        )
    lines.append(
        "\nValidation selected semantic residual strengths of "
        + ", ".join(f"{p['alpha']:g} for {p['method']}" for p in plans)
        + ". The original ensemble retains its earlier validation choice."
    )
    clean = summary.query("split=='test' and subset=='unseen_text'").set_index("name")
    lines.append(
        f"\nOn the {int(clean.loc['CLIP', 'queries']):,} common unseen-text captions, test mean recall was "
        + ", ".join(f"{r.mean_recall:.2f}% for {name}" for name, r in clean.iterrows())
        + "."
    )
    lines.append(
        "\n[Validation and test metrics, including latency](summary.csv) · [Paired image-level bootstrap intervals](paired_comparisons.csv) · [Locked semantic alphas](selection.json)"
    )
    for row in intervals:
        if row["split"] == "test" and row["subset"] == "all" and row["metric"] == "mean_recall":
            lines.append(
                f"\n{row['method']} minus {row['comparator']} in mean recall: {row['delta']:+.3f} percentage points (paired 95% CI {row['ci_low']:+.3f} to {row['ci_high']:+.3f})."
            )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    save_json(
        dict(
            status="passed",
            semantic_signature=sig,
            original_signature=history["signature"],
            seeds=seeds,
            bootstrap="nonempty" if nonempty else "legacy",
        ),
        out / "comparison.json",
    )
    print(test.to_string(), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description="Held-out caption-to-image evaluation")
    add_config_args(p, "configs/retrieval/retrieval.yaml")
    p.add_argument("--split", choices=["val", "test"])
    p.add_argument(
        "--compare-with",
        metavar="BASELINE_CONFIG",
        help="Comparison mode: evaluate --config against this baseline config on val and test",
    )
    a = p.parse_args(argv)
    cfg = config_from_args(a)
    if a.compare_with:
        compare(cfg, read_config(locate(a.compare_with)))
    else:
        evaluate(cfg, a.split or cfg["data"]["split"])
