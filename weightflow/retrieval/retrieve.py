"""Rank held-out gallery images for text queries with a trained weight generator."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from weightflow.io import add_config_args, config_from_args
from weightflow.retrieval.features import Encoder, cache_split
from weightflow.retrieval.retriever import Retriever

__all__ = ["retrieve", "main"]


def retrieve(args):
    cfg = config_from_args(args)
    if args.device:
        cfg["execution"]["device"] = args.device
    if args.checkpoint:
        cfg["generator"]["checkpoint"] = args.checkpoint
    if args.selection:
        decision = json.loads(Path(args.selection).read_text())
        p = decision["ensemble"]
        cfg["generator"].update(
            checkpoint=p["checkpoint"],
            num_samples=p["k"],
            integration_steps=p["steps"],
            solver=p["solver"],
        )
        cfg["retrieval"].update(
            alpha=p["alpha"], aggregation=p["aggregation"], candidate_pool_size=decision["pool"]
        )
    if args.num_samples is not None:
        cfg["generator"]["num_samples"] = args.num_samples
    if args.mode:
        cfg["retrieval"]["mode"] = args.mode
    if args.alpha is not None:
        cfg["retrieval"]["alpha"] = args.alpha
    if args.top_k < 1:
        raise ValueError("top-k must be positive")
    torch.set_num_threads(3)
    rt = Retriever(cfg)
    d = cache_split(cfg, args.split or cfg["data"]["split"])
    if args.query:
        captions = args.query
        q = Encoder(rt.encoder, rt.device, rt.clip_cache).encode(captions, text=True)
        ids = torch.tensor(
            [int.from_bytes(hashlib.sha256(t.encode()).digest()[:7], "big") for t in captions]
        )
    else:
        lookup = {v: i for i, v in enumerate(d["query_ids"].tolist())}
        ix = [lookup[i] for i in args.query_id]
        captions = [d["captions"][i] for i in ix]
        q = d["queries"][ix]
        ids = d["query_ids"][ix]
    output = []
    for batch in rt.retrieve(q, ids, d["images"], seed=args.seed, top_k=args.top_k):
        for scores, indices in zip(batch["scores"], batch["indices"]):
            hits = [
                dict(
                    rank=j + 1,
                    image_id=int(d["image_ids"][i]),
                    path="/".join(d["paths"][i]),
                    score=float(s),
                )
                for j, (s, i) in enumerate(zip(scores, indices))
            ]
            output.append(dict(query=captions[len(output)], hits=hits))
    result = json.dumps(output, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(result + "\n")
    print(result)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Rank held-out gallery images for text using a trained weight generator"
    )
    add_config_args(p, "configs/retrieval/retrieval.yaml")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--checkpoint")
    source.add_argument(
        "--selection", help="Use the ensemble and pool settings from a validation selection.json"
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--query", action="append")
    group.add_argument("--query-id", action="append", type=int)
    p.add_argument("--num-samples", type=int)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--alpha", type=float)
    p.add_argument("--mode", choices=["exhaustive", "two_stage"])
    p.add_argument("--split", choices=["val", "test"])
    p.add_argument("--device")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output")
    retrieve(p.parse_args(argv))
