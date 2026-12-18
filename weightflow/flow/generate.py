"""Generate retrieval-MLP parameters from a Stage B checkpoint."""

import argparse

import torch

from weightflow.clip import Clip
from weightflow.flow.corpus import TeacherCorpus
from weightflow.flow.matching import source
from weightflow.flow.models import checkpoint_path, load_generator
from weightflow.io import device_for, resolve, save_tensor
from weightflow.mlp import unflatten

__all__ = ["encode_text", "generate", "main"]


@torch.inference_mode()
def encode_text(texts, checkpoint, device, cache_dir=None):
    meta = checkpoint["encoder"]
    return Clip(meta["backbone"], meta["pretrained"], device, cache_dir).encode(texts, text=True)


def generate(args):
    device = device_for(args.device)
    model, ckpt = load_generator(args.checkpoint, device)
    cfg = ckpt["config"]
    if args.query:
        q = encode_text(args.query, ckpt, device)
    else:
        corpus = TeacherCorpus(cfg)
        if corpus.run_id != ckpt["run_id"]:
            raise ValueError("Cache does not match checkpoint")
        lookup = {int(v): i for i, v in enumerate(corpus.header["query_ids"].tolist())}
        q = corpus.query[[lookup[v] for v in args.query_id]]
    k = (
        args.num_samples
        if args.num_samples is not None
        else cfg["generation"]["num_samples_per_query"]
    )
    steps = args.num_steps if args.num_steps is not None else cfg["generation"]["integration_steps"]
    solver = args.solver or cfg["generation"]["integration_method"]
    rng = torch.Generator(device=device).manual_seed(args.seed)
    samples, paths = [], []
    for batch in q.split(cfg["generation"]["query_batch_size"]):
        noise = source((len(batch) * k, model.dim), cfg["flow_matching"]["source_std"], device, rng)
        result = model.generate(
            batch, k, steps, solver, initial_noise=noise, trajectory=args.trajectory
        )
        if args.trajectory:
            w, path = result
            paths.append(path.cpu().reshape(steps + 1, len(batch), k, -1))
        else:
            w = result
        samples.append(w.cpu())
    w = torch.cat(samples)
    data = dict(
        weights=w,
        query_embeddings=q.cpu(),
        queries=args.query,
        query_ids=args.query_id,
        parameter_spec=ckpt["parameter_spec"],
        seed=args.seed,
        solver=solver,
        steps=steps,
        checkpoint=str(args.checkpoint),
        run_id=ckpt["run_id"],
    )
    if paths:
        data["representation_trajectory"] = torch.cat(paths, dim=1)
    if args.state_dicts:
        data["state_dicts"] = [[unflatten(v, ckpt["parameter_spec"]) for v in row] for row in w]
    out = args.output or resolve(cfg["training"]["output"]) / "generated.pt"
    save_tensor(data, out)
    print(f"Saved {list(w.shape)} weights to {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Generate retrieval-MLP parameters")
    p.add_argument("--checkpoint", required=True, help="Checkpoint file or run directory")
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--query", action="append")
    inputs.add_argument("--query-id", action="append", type=int)
    p.add_argument("--num-samples", type=int)
    p.add_argument("--num-steps", type=int)
    p.add_argument("--solver", choices=["rk4", "euler"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trajectory", action="store_true")
    p.add_argument("--state-dicts", action="store_true")
    p.add_argument("--output")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    args.checkpoint = checkpoint_path(args.checkpoint)
    generate(args)
