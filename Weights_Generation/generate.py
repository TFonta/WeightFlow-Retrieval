import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

import torch
from torch.nn.functional import normalize

from Weights_Generation.common import device_for, resolve, save_tensor, unflatten
from Weights_Generation.data.weight_dataset import TeacherCorpus
from Weights_Generation.flow_matching.objectives import source
from Weights_Generation.utils.checkpointing import load_generator


@torch.inference_mode()
def encode_text(texts, checkpoint, device):
    import open_clip
    from open_clip.openai import load_openai_model

    meta = checkpoint["encoder"]
    name, tag = meta["backbone"], meta["pretrained"]
    if tag == "openai":
        model = load_openai_model(
            name, precision="fp32", device=device, cache_dir=str(Path("~/.cache/clip").expanduser())
        )
    else:
        model = open_clip.create_model(name, pretrained=tag, device=device)
    model.requires_grad_(False).eval()
    tokens = open_clip.get_tokenizer(name)(texts).to(device)
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        encoded = model.encode_text(tokens)
    return normalize(encoded.float())


def main(args):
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate retrieval-MLP parameters")
    p.add_argument("--checkpoint", required=True)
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
    main(p.parse_args())
