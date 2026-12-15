import torch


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
