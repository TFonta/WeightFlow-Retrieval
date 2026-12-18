"""Validate the residual strength of the three semantic scorers, then compare seven methods."""

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from Retrieval.evaluation.comparison import paired_intervals
from Retrieval.evaluation.protocol import plan_for
from Retrieval.data import Encoder, audit, cache_split
from Retrieval.evaluation.experiment import benchmark, run_group, save_json, write_frame
from Retrieval.evaluation.metrics import metrics
from Retrieval.models.generated_retriever import Retriever
from Retrieval.evaluation.protocol import signature
from Weights_Generation.common import load_tensor, read_config, resolve


def read(path):
    return json.loads(path.read_text())


def run():
    torch.set_num_threads(3)
    orig = read_config(resolve("Retrieval/configs/retrieval.yaml"))
    cfg = read_config(resolve("Retrieval/configs/semantic_full.yaml"))
    old = resolve(orig["output"])
    out = resolve(cfg["output"]) / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    history = read(old / "selection.json")
    original_plans = read(old / "independent_alpha/selection.json")["plans"] + [history["ensemble"]]
    semantic = Retriever(cfg)
    original = Retriever(orig, history["ensemble"]["checkpoint"])
    seeds = cfg["evaluation"]["seeds"]
    assert seeds == history["seeds"] and signature(orig) == history["signature"]
    sig = signature(cfg)
    audits = {}
    for name, conf in (("original", orig), ("semantic", cfg)):
        path = out / (name + "_audit")
        audits[name] = audit(dict(conf, output=str(path)))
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
    assert (locked["k"], locked["steps"], locked["solver"], locked["aggregation"]) == (
        8,
        5,
        "euler",
        "logsumexp",
    )
    select_file = out / "selection.json"
    if select_file.exists():
        selection = read(select_file)
        if selection["signature"] != sig:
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
        write_frame(tuning, out / "validation_alpha.csv")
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
    encoder = Encoder(semantic.encoder, semantic.device)
    for split in ("val", "test"):
        d = cache_split(cfg, split)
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
                if set(times.signature) != {sig}:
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
                write_frame(times, timer)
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
            ):
                intervals.append(dict(row, split=split))
    write_frame(tables, out / "per_seed.csv")
    write_frame(intervals, out / "paired_comparisons.csv")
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
        "Three-seed exhaustive text-to-image retrieval on 25,010 test captions against 5,000 images. Alpha was selected on validation. The common unseen-text subset excludes normalized captions encountered by either generator.",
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
            "The original single-positive teacher corpus contains 566,747 captions. The new train-only semantic teacher corpus contains 414,113. The two Stage B fits apply their own training eligibility masks. This comparison cannot isolate semantic supervision from the corpus change.",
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
        ),
        out / "comparison.json",
    )
    print(test.to_string(), flush=True)


if __name__ == "__main__":
    run()
