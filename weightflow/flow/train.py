"""Train the conditional weight flow (EMA, resumable, one checkpoint per epoch)."""

import argparse
import copy
import fcntl
import json
import math
import time

import torch

from weightflow.flow.corpus import TeacherCorpus
from weightflow.flow.matching import loss
from weightflow.flow.models import WeightFlow
from weightflow.flow.preprocessing import fit, fit_pca
from weightflow.io import (
    add_config_args,
    config_from_args,
    device_for,
    load_tensor,
    resolve,
    save_tensor,
)

__all__ = ["train", "main"]


def train(cfg, resume=None, device_name=None):
    out = resolve(cfg["training"]["output"])
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _train(cfg, out, resume, device_name)


def _train(cfg, out, resume, device_name):
    training, flow_config = cfg["training"], cfg["flow_matching"]
    if (
        flow_config["prediction_type"] != "velocity"
        or flow_config["time_distribution"] != "uniform"
        or flow_config["sigma"] < 0
        or not 0 <= flow_config["null_condition_probability"] < 1
    ):
        raise ValueError(
            "Expected uniform-time velocity matching, nonnegative sigma and null probability in [0,1)"
        )
    if training["optimizer"] != "adamw" or training["scheduler"] != "cosine":
        raise ValueError("Supported optimizer and scheduler are AdamW and cosine")
    if (
        min(
            training["epochs"],
            training["batch_size"],
            training["gradient_accumulation"],
            training["patience"],
            cfg["data"]["shuffle_shards_per_block"],
        )
        < 1
        or not 0 <= training["ema_decay"] < 1
    ):
        raise ValueError("Invalid training sizes or EMA decay")
    device = device_for(device_name or training["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
    torch.manual_seed(training["seed"])
    torch.set_num_threads(3)
    corpus = TeacherCorpus(cfg)
    dataset_stats = corpus.summary()
    print(json.dumps(dataset_stats), flush=True)
    prev = load_tensor(resume) if resume else None
    if prev:
        if (
            prev["run_id"] != corpus.run_id
            or prev["split_id"] != corpus.split_id
            or prev["config"] != cfg
        ):
            raise ValueError("Resume requires matching configuration and teacher dataset")
        preprocessing = prev["preprocessing"]
    else:
        if (out / "latest.pt").exists():
            raise FileExistsError("Use --resume with latest.pt or select a fresh training.output")
        preprocessing = fit(corpus, cfg["data"])
        if cfg["pca"]["enabled"]:
            preprocessing.update(
                fit_pca(corpus, preprocessing, cfg["pca"], device, training["seed"])
            )
    model = WeightFlow(cfg, dataset_stats["text_dim"], preprocessing).to(device)
    field = model.field
    ema = copy.deepcopy(field).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        field.parameters(),
        lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
        fused=device.type == "cuda",
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=training["epochs"])
    precision = training["mixed_precision"]
    if precision not in ("bf16", "fp32"):
        raise ValueError("Select bf16 or fp32")
    use_amp = precision == "bf16" and device.type == "cuda" and torch.cuda.is_bf16_supported()
    flow_rng = torch.Generator(device=device).manual_seed(training["seed"])
    history, best, stale = [], math.inf, 0
    if prev:
        field.load_state_dict(prev["field"])
        ema.load_state_dict(prev["ema"])
        optimizer.load_state_dict(prev["optimizer"])
        schedule.load_state_dict(prev["scheduler"])
        history, best, stale = prev["history"], prev["best"], prev["stale"]
        flow_rng.set_state(prev["flow_rng"])
        torch.set_rng_state(prev["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(prev["device_rng"], device)
        del prev
    for epoch in range(len(history), training["epochs"]):
        if stale >= training["patience"]:
            break
        start = time.monotonic()
        learning_rate = optimizer.param_groups[0]["lr"]
        results = []
        for validation in (False, True):
            field.train(not validation)
            stream = corpus.batches(
                validation,
                training["batch_size"],
                None if validation else training["seed"] + epoch,
                cfg["data"]["shuffle_shards_per_block"],
                residual=cfg["data"]["use_residual_weights"],
            )
            generator = (
                torch.Generator(device=device).manual_seed(training["seed"] + 297)
                if validation
                else flow_rng
            )
            expected = dataset_stats["validation_teachers" if validation else "training_teachers"]
            total = seen = pending = 0
            optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(not validation):
                for i, (weights, queries) in enumerate(stream):
                    target = model.encode(
                        weights.to(device), residual_input=cfg["data"]["use_residual_weights"]
                    )
                    queries = queries.to(device)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                        value = loss(
                            ema if validation else field,
                            target,
                            queries,
                            flow_config,
                            generator,
                            not validation,
                        )
                    loss_value = value.item()
                    if not math.isfinite(loss_value):
                        raise FloatingPointError(f"Nonfinite loss at epoch {epoch + 1}, batch {i}")
                    total += loss_value * len(weights)
                    seen += len(weights)
                    if not validation:
                        (value * len(weights)).backward()
                        pending += len(weights)
                        if (i + 1) % training["gradient_accumulation"] == 0 or seen == expected:
                            gradients = [p.grad for p in field.parameters() if p.grad is not None]
                            torch._foreach_mul_(gradients, 1 / pending)
                            torch.nn.utils.clip_grad_norm_(
                                field.parameters(),
                                training["gradient_clip"],
                                error_if_nonfinite=True,
                            )
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                            with torch.no_grad():
                                torch._foreach_lerp_(
                                    list(ema.parameters()),
                                    list(field.parameters()),
                                    1 - training["ema_decay"],
                                )
                            pending = 0
            if seen != expected or seen == 0:
                raise RuntimeError(f"Expected {expected} examples, received {seen}")
            results.append(total / seen)
        schedule.step()
        train_loss, val_loss = results
        improved = val_loss < best
        best = min(best, val_loss)
        stale = 0 if improved else stale + 1
        row = dict(
            epoch=epoch + 1,
            training_loss=train_loss,
            validation_loss=val_loss,
            learning_rate=learning_rate,
            seconds=time.monotonic() - start,
        )
        history.append(row)
        print(json.dumps(row), flush=True)
        checkpoint = dict(
            config=cfg,
            text_dim=dataset_stats["text_dim"],
            preprocessing=preprocessing,
            reference_weights=corpus.reference,
            parameter_spec=corpus.spec,
            run_id=corpus.run_id,
            split_id=corpus.split_id,
            encoder=corpus.header["metadata"]["encoder"],
            dataset_statistics=dataset_stats,
            field=field.state_dict(),
            ema=ema.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=schedule.state_dict(),
            history=history,
            best=best,
            stale=stale,
            flow_rng=flow_rng.get_state(),
            cpu_rng=torch.get_rng_state(),
            device_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            precision="bf16" if use_amp else "fp32",
        )
        if improved:
            save_tensor(checkpoint, out / "best.pt")
        save_tensor(checkpoint, out / "latest.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Best EMA validation loss {best:.6f} in {out}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train a continuous-text conditional weight flow")
    add_config_args(parser)
    parser.add_argument(
        "--resume",
        help="Checkpoint to resume from; 'auto' uses <training.output>/latest.pt if it exists",
    )
    parser.add_argument("--device")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    resume = args.resume
    if resume == "auto":
        latest = resolve(cfg["training"]["output"]) / "latest.pt"
        resume = str(latest) if latest.exists() else None
    train(cfg, resume, args.device)
