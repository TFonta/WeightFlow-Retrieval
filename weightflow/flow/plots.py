"""Figures of the held-out generative evaluation."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save(fig, path):
    fig.tight_layout()
    for ext in (".png", ".pdf"):
        fig.savefig(path.with_suffix(ext), dpi=150)
    plt.close(fig)


def plot_results(
    out,
    ckpt,
    real,
    generated,
    layers,
    distribution,
    diversity,
    real_xy,
    gen_xy,
    path_xy,
    latency,
    report,
):
    history = pd.DataFrame(ckpt["history"])
    fig, ax = plt.subplots()
    for key in ["training_loss", "validation_loss"]:
        ax.plot(history.epoch, history[key], "o-", label=key)
    ax.set(xlabel="Epoch", ylabel="Flow matching MSE")
    ax.legend()
    save(fig, out / "loss")
    fig, ax = plt.subplots()
    for label, values in [("Real", real), ("Generated", generated)]:
        ax.hist(
            values.flatten()[::29].cpu().numpy(),
            bins=80,
            density=True,
            histtype="step",
            label=label,
        )
    ax.set(xlabel="Parameter value", ylabel="Density")
    ax.legend()
    save(fig, out / "parameters")
    frame = pd.DataFrame(layers)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, metric in zip(axes, ["mean", "std"]):
        frame.pivot(index="layer", columns="source", values=metric).plot.bar(ax=ax, rot=0)
        ax.set(ylabel=f"Parameter {metric}", xlabel="MLP layer")
    save(fig, out / "layers")
    for title, measures in [("norms", distribution), ("diversity", diversity)]:
        fig, axes = plt.subplots(1, len(measures["real"]), figsize=(4 * len(measures["real"]), 4))
        for ax, metric in zip(axes, measures["real"]):
            for name in measures:
                data = measures[name][metric].cpu().numpy()
                if len(data):
                    ax.hist(data, bins=32, density=True, histtype="step", label=name)
            ax.set(xlabel=metric.replace("_", " "), ylabel="Density")
            ax.legend()
        save(fig, out / title)
    fig, ax = plt.subplots()
    for label, x in [("Real", real_xy), ("Generated", gen_xy)]:
        ax.scatter(*x.T, s=8, alpha=0.4, label=label)
    ax.set(xlabel="Training PC1", ylabel="Training PC2")
    ax.legend()
    save(fig, out / "projection")
    fig, ax = plt.subplots()
    for path in path_xy.transpose(1, 0, 2):
        ax.plot(*path.T)
        ax.scatter(*path[-1], marker="x")
    ax.set(
        xlabel="Training PC1",
        ylabel="Training PC2",
        title="One held-out caption · endpoints marked ×",
    )
    save(fig, out / "trajectories")
    fig, ax = plt.subplots()
    for solver, group in pd.DataFrame(latency).groupby("solver"):
        ax.plot(group.steps, 1000 * group.seconds, "o-", label=solver)
    ax.set(xlabel="ODE steps", ylabel="Batch latency (ms)")
    ax.legend()
    save(fig, out / "latency")
    if "pca" in report:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        ratios = ckpt["preprocessing"]["explained_ratio"].numpy()
        axes[0].plot(np.arange(1, len(ratios) + 1), ratios.cumsum())
        axes[0].set(xlabel="Components", ylabel="Cumulative explained variance")
        axes[1].bar(
            ["Train", "Validation"],
            [report["pca"]["training_normalized_mse"], report["pca"]["heldout_normalized_mse"]],
        )
        axes[1].set(ylabel="Reconstruction MSE (normalized)")
        save(fig, out / "pca_preprocessing")
