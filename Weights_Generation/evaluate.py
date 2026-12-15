import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from time import perf_counter

import pandas as pd
import torch

from Weights_Generation.common import (
    batched_forward,
    device_for,
    retrieval_model,
    unflatten,
)
from Weights_Generation.data.weight_dataset import TeacherCorpus
from Weights_Generation.flow_matching.objectives import loss, source
from Weights_Generation.utils.checkpointing import load_generator
from Weights_Generation.utils.visualization import plot_results


def within(groups, valid):
    i, j = torch.triu_indices(groups.shape[1], groups.shape[1], offset=1, device=groups.device)
    return (groups[:, i] - groups[:, j]).norm(dim=-1)[valid[:, i] & valid[:, j]]


def mmd(x, y, bandwidth):
    def kernel(a, b):
        return torch.exp(-torch.cdist(a, b).square() / (2 * bandwidth.square()))

    xx, yy = kernel(x, x), kernel(y, y)
    return (
        (xx.sum() - xx.diag().sum()) / (len(x) * (len(x) - 1))
        + (yy.sum() - yy.diag().sum()) / (len(y) * (len(y) - 1))
        - 2 * kernel(x, y).mean()
    )


def stats(values):
    if not values.numel():
        return dict(mean=None, std=None, median=None)
    return dict(
        mean=values.mean().item(),
        std=values.std(correction=0).item(),
        median=values.median().item(),
    )


def neighbors(x, training):
    return torch.cat([torch.cdist(block, training).min(1).values for block in x.split(64)])


@torch.inference_mode()
def evaluate(path, out=None, device_name="auto"):
    device = device_for(device_name)
    torch.set_num_threads(3)
    model, ckpt = load_generator(path, device)
    cfg = ckpt["config"]
    e, g = cfg["evaluation"], cfg["generation"]
    seed = e["seed"]
    torch.manual_seed(seed)
    corpus = TeacherCorpus(cfg)
    if corpus.run_id != ckpt["run_id"] or corpus.split_id != ckpt["split_id"]:
        raise ValueError("Evaluation dataset differs from the training checkpoint")
    out = Path(out or Path(path).parent / "evaluation")
    out.mkdir(parents=True, exist_ok=True)
    rows, real = corpus.samples(True, e["num_queries"], seed, whole_queries=True)
    if len(rows) < 2 or g["num_samples_per_query"] < 2:
        raise ValueError("Diversity evaluation requires at least two queries and two samples")
    q, real = corpus.query[rows].to(device), real.to(device)
    valid = corpus.mask[rows].to(device)
    real_flat = real[valid]
    ref = corpus.reference.to(device)
    train_rows, train = corpus.samples(False, e["neighbor_train_teachers"], seed + 1)
    train = train.to(device)
    if len(train) < 2:
        raise ValueError("Need at least two training reference weights")
    k = g["num_samples_per_query"]
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = source(
        (len(q) * k, model.dim), cfg["flow_matching"]["source_std"], device, generator
    ).reshape(len(q), k, -1)
    # A randomized cycle is a derangement even for small evaluation sets.
    order = torch.randperm(len(q), device=device, generator=generator)
    shuffled = torch.empty_like(q)
    shuffled[order] = q[order.roll(1)]
    conditions = {"correct": q, "shuffled": shuffled, "unconditional": torch.zeros_like(q)}
    report = dict(
        queries=len(q),
        seed=seed,
        checkpoint_epoch=ckpt["history"][-1]["epoch"],
        full_validation_loss=ckpt["history"][-1]["validation_loss"],
        training_bank=len(train),
        heldout_teachers=len(real_flat),
        generation_samples_per_query=k,
        dataset_run_id=corpus.run_id,
        model=cfg["model"]["architecture"],
    )
    # Fix the RBF bandwidth before examining the generated distributions.
    bandwidth = torch.pdist(train[: min(512, len(train))]).median().clamp_min(1e-8)
    report["rbf_bandwidth"] = bandwidth.item()

    def generate(condition, initial):
        parts = []
        for qq, nn in zip(
            condition.split(g["query_batch_size"]), initial.split(g["query_batch_size"])
        ):
            parts.append(
                model.generate(
                    qq,
                    k,
                    g["integration_steps"],
                    g["integration_method"],
                    initial_noise=nn.reshape(-1, model.dim),
                )
            )
        return torch.cat(parts)

    ablations = []
    actual = None
    real_centers = real.masked_fill(~valid[:, :, None], 0).sum(1) / valid.sum(1, keepdim=True)
    teacher_condition = q[:, None, :].expand(-1, real.shape[1], -1)
    for name, condition in conditions.items():
        w = generate(condition, noise)
        if name == "correct":
            actual = w
        target_cond = condition[:, None, :].expand_as(teacher_condition)[valid]
        rng = torch.Generator(device=device).manual_seed(seed + 8)
        objective = loss(
            model.field, model.encode(real_flat), target_cond, cfg["flow_matching"], rng
        )
        paired = torch.cdist(w, real).masked_fill(~valid[:, None, :], 0).sum((1, 2)) / (
            k * valid.sum(1)
        )
        ablations.append(
            dict(
                condition=name,
                flow_loss=objective.item(),
                paired_teacher_l2=paired.mean().item(),
                centroid_l2=(w.mean(1) - real_centers).norm(dim=1).mean().item(),
                paired_change_from_correct=(w - actual).norm(dim=-1).mean().item(),
                marginal_mmd2=mmd(w.flatten(0, 1), real_flat, bandwidth).item(),
            )
        )
    shared = generate(q, noise[:1].expand(len(q), -1, -1))
    report["different_queries_identical_noise_l2"] = (
        (shared - shared.roll(1, 0)).norm(dim=-1).mean().item()
    )
    report["conditioning"] = ablations
    report["query_ids"] = corpus.header["query_ids"][rows].tolist()
    report["training_bank_queries"] = len(train_rows.unique())
    report["null_condition_training_probability"] = cfg["flow_matching"][
        "null_condition_probability"
    ]
    groups = {"real": real, "generated": actual}
    distribution, layer_rows, diversity = {}, [], {}
    for name, w in groups.items():
        mask = valid if name == "real" else torch.ones(w.shape[:2], dtype=torch.bool, device=device)
        flat = w[mask]
        centers = w.masked_fill(~mask[:, :, None], 0).sum(1) / mask.sum(1, keepdim=True)
        distribution[name] = dict(
            weight_norm=flat.norm(dim=1),
            residual_norm=(flat - ref).norm(dim=1),
            nearest_training_bank_l2=neighbors(flat, train),
        )
        diversity[name] = dict(within=within(w, mask), between=torch.pdist(centers))
        for layer in dict.fromkeys(p["name"].rsplit(".", 1)[0] for p in corpus.spec):
            pieces = [
                flat[:, p["offset"] : p["offset"] + p["size"]]
                for p in corpus.spec
                if p["name"].rsplit(".", 1)[0] == layer
            ]
            values = torch.cat(pieces, 1)
            layer_rows.append(
                dict(
                    source=name,
                    layer=layer,
                    mean=values.mean().item(),
                    std=values.std(correction=0).item(),
                )
            )
    # One exhaustive scan for both held-out teachers and generated samples.
    # Bound the distance matrix to the evaluation sample x one training chunk.
    comparison = torch.cat((real_flat, actual.flatten(0, 1)))
    nearest = comparison.new_full((len(comparison),), torch.inf)
    compared = 0
    for training_chunk, _ in corpus.batches(False, 2048):
        distances = torch.cdist(comparison, training_chunk.to(device))
        nearest = torch.minimum(nearest, distances.amin(1))
        compared += len(training_chunk)
    if compared != ckpt["dataset_statistics"]["training_teachers"] or not nearest.isfinite().all():
        raise RuntimeError("Incomplete nearest-neighbor scan")
    report["exact_neighbor_training_teachers"] = compared
    distribution["real"]["nearest_training_l2"] = nearest[: len(real_flat)]
    distribution["generated"]["nearest_training_l2"] = nearest[len(real_flat) :]
    report["distributions"] = {
        name: {k: stats(v) for k, v in values.items()} for name, values in distribution.items()
    }
    report["diversity"] = {
        name: {k: stats(v) for k, v in values.items()} for name, values in diversity.items()
    }
    probes = corpus.probe_embeddings(e["probes"]).to(device)
    net = retrieval_model(corpus.spec).to(device)
    report["within_query_probe_rms"] = {}
    for name, w in groups.items():
        mask = valid if name == "real" else torch.ones(w.shape[:2], dtype=torch.bool, device=device)
        flat = w[mask]
        responses = []
        for v in flat.split(64):
            responses.append(batched_forward(net, corpus.spec, v, probes.expand(len(v), -1, -1)))
        output = torch.cat(responses)
        net.load_state_dict(unflatten(flat[0], corpus.spec), strict=True)
        torch.testing.assert_close(net(probes), output[0], rtol=1e-4, atol=2e-5)
        if not output.isfinite().all():
            raise FloatingPointError("Nonfinite reconstructed MLP outputs")
        padded = output.new_zeros((*mask.shape, len(probes)))
        padded[mask] = output
        report["within_query_probe_rms"][name] = stats(within(padded, mask) / len(probes) ** 0.5)
    report["finite_networks_checked"] = len(q) * k
    durations = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    for solver in ("euler", "rk4"):
        for steps in sorted({4, 16, g["integration_steps"]}):
            args = (q[:4], k, steps, solver)
            initial = noise[:4].flatten(0, 1)
            model.generate(*args, initial_noise=initial)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
            for _ in range(3):
                model.generate(*args, initial_noise=initial)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            durations.append(
                dict(
                    solver=solver,
                    steps=steps,
                    networks=len(initial),
                    seconds=(perf_counter() - start) / 3,
                )
            )
    _, trajectory = model.generate(
        q[:1],
        k,
        g["integration_steps"],
        g["integration_method"],
        initial_noise=noise[0],
        trajectory=True,
    )
    # Display axes are fitted to train-only reference weights in original parameter space.
    center = train.mean(0)
    _, _, axes = torch.pca_lowrank(
        train - center, q=min(6, len(train), train.shape[1]), center=False
    )

    def coords(x):
        return ((x - center) @ axes[:, :2]).cpu().numpy()

    real_xy, gen_xy = coords(real_flat), coords(actual.flatten(0, 1))
    path_xy = coords(model.decode(trajectory))
    projected = []
    for name, xy in [("real", real_xy), ("generated", gen_xy)]:
        mask = valid.cpu() if name == "real" else torch.ones(len(q), k, dtype=torch.bool)
        i, j = mask.nonzero(as_tuple=True)
        frame = pd.DataFrame(
            dict(
                source=name,
                query_id=corpus.header["query_ids"][rows[i]].numpy(),
                replica=j.numpy(),
                pc1=xy[:, 0],
                pc2=xy[:, 1],
            )
        )
        for key, values in distribution[name].items():
            frame[key] = values.cpu().numpy()
        projected.append(frame)
    pd.concat(projected).to_csv(out / "samples.csv", index=False)
    pd.DataFrame(
        [
            dict(step=i, time=i / g["integration_steps"], sample=j, pc1=x, pc2=y)
            for i, points in enumerate(path_xy)
            for j, (x, y) in enumerate(points)
        ]
    ).to_csv(out / "trajectory.csv", index=False)

    if hasattr(model, "components"):
        recovered = model.decode(model.encode(real_flat))
        report["pca"] = dict(
            explained_variance=model.explained_ratio.sum().item(),
            training_normalized_mse=model.train_pca_mse.item(),
            heldout_normalized_mse=((recovered - real_flat) / model.scale).square().mean().item(),
            heldout_weight_mse=(recovered - real_flat).square().mean().item(),
        )
    pd.DataFrame(layer_rows).to_csv(out / "layer_stats.csv", index=False)
    pd.DataFrame(durations).to_csv(out / "latency.csv", index=False)
    pd.DataFrame(ablations).to_csv(out / "conditioning.csv", index=False)
    pd.DataFrame(ckpt["history"]).to_csv(out / "loss.csv", index=False)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_results(
        out,
        ckpt,
        real_flat,
        actual.flatten(0, 1),
        layer_rows,
        distribution,
        diversity,
        real_xy,
        gen_xy,
        path_xy,
        durations,
        report,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Held-out generative weight evaluation")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    evaluate(args.checkpoint, args.output, args.device)
