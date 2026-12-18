"""Velocity-matching objective, noise source and ODE solvers."""

import torch

__all__ = ["source", "loss", "integrate"]


def source(shape, std, device, generator):
    if std <= 0:
        raise ValueError("source_std must be positive")
    return std * torch.randn(shape, device=device, generator=generator)


def loss(model, target, q, config, generator, drop_condition=False):
    x0 = source(target.shape, config["source_std"], target.device, generator)
    t = torch.rand(len(q), 1, device=q.device, generator=generator)
    xt = torch.lerp(x0, target, t)
    if config["sigma"]:
        xt = xt + torch.randn(xt.shape, device=q.device, generator=generator) * config["sigma"]
    if drop_condition:
        null = (
            torch.rand(len(q), 1, device=q.device, generator=generator)
            < config["null_condition_probability"]
        )
        q = q.masked_fill(null, 0)
    pred = model(xt, t, q).float()
    return (pred - (target - x0)).square().mean()


def integrate(field, x, q, steps, solver, trajectory=False):
    if steps < 1 or solver not in {"rk4", "euler"}:
        raise ValueError("Expected positive step count and rk4 or euler")
    dt = 1 / steps
    path = [x] if trajectory else None
    for i in range(steps):
        t = x.new_full((len(x), 1), i * dt)
        k1 = field(x, t, q)
        if solver == "euler":
            x = x + dt * k1
        else:
            k2 = field(x + dt * k1 / 2, t + dt / 2, q)
            k3 = field(x + dt * k2 / 2, t + dt / 2, q)
            k4 = field(x + dt * k3, t + dt, q)
            x = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if trajectory:
            path.append(x)
    return (x, torch.stack(path)) if trajectory else x
