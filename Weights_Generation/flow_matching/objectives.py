import torch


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
