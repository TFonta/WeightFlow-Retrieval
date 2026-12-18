"""Shared experiment identity and scoring plans, independent of CLI entry points."""

from Weights_Generation.common import digest, resolve


def signature(cfg):
    """Invalidate cached results when configuration or model artifacts change.

    Keep this fingerprint stable across code-only refactors: saved selections and
    experiment caches already contain its value.
    """
    files = [
        resolve(path)
        for path in {
            cfg["generator"]["checkpoint"],
            *cfg["sweeps"]["checkpoints"],
            cfg["data"]["stage_a"],
        }
    ]
    return digest(
        [
            cfg,
            [(str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in sorted(files)],
        ]
    )


def plan_for(base, method, alpha):
    """Use one network for B3/B7 and the configured ensemble size for other methods."""
    plan = dict(base, method=method, alpha=float(alpha), mode="exhaustive")
    plan["k"] = 1 if method in ("B3", "B7") else base["k"]
    return plan
