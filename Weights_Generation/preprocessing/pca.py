"""Two-pass randomized covariance range finder for bounded-memory PCA."""

import torch
from Weights_Generation.preprocessing.normalization import normalize


@torch.no_grad()
def fit_pca(corpus, state, config, device, seed):
    moments = {k: v.to(device) for k, v in state.items()}
    dim = len(state["mean"])
    k = config["n_components"]
    if not 1 <= k <= min(dim, corpus.summary()["training_teachers"] - 1):
        raise ValueError("PCA rank exceeds training sample or feature dimension")
    rank = min(k + config["oversampling"], dim)
    rng = torch.Generator(device=device).manual_seed(seed)
    omega = torch.randn(dim, rank, device=device, generator=rng)
    y = torch.zeros_like(omega, dtype=torch.float64)
    total = torch.zeros(dim, device=device, dtype=torch.float64)
    squares = torch.zeros((), device=device, dtype=torch.float64)
    n = 0
    for w, _ in corpus.batches(False, 1024):
        x = normalize(w.to(device), moments)
        total += x.sum(0, dtype=torch.float64)
        squares += x.square().sum(dtype=torch.float64)
        y += x.T @ (x @ omega)
        n += len(x)
    mean = total / n
    y -= n * mean[:, None] * (mean @ omega.double())[None, :]
    basis = torch.linalg.qr(y, mode="reduced").Q.float()
    cov = torch.zeros(rank, rank, device=device, dtype=torch.float64)
    for w, _ in corpus.batches(False, 1024):
        projected = (normalize(w.to(device), moments) - mean.float()) @ basis
        cov += projected.double().T @ projected.double()
    values, vectors = torch.linalg.eigh(cov / n)
    values = values.flip(0).clamp_min(0)
    variance = squares / n - mean.square().sum()
    if not variance > 0:
        raise ValueError("Zero training variance for PCA")
    ratios = values / variance
    threshold = config.get("explained_variance_threshold")
    if threshold is not None:
        if not 0 < threshold <= 1 or ratios[:k].sum() < threshold:
            raise ValueError("Variance threshold unreachable with configured PCA rank cap")
        k = int(torch.searchsorted(ratios.cumsum(0), threshold)) + 1
    components = basis @ vectors.flip(1)[:, :k].float()
    return dict(
        pca_mean=mean.cpu().float(),
        components=components.cpu(),
        explained_ratio=ratios[:k].cpu().float(),
        train_pca_mse=((variance - values[:k].sum()).clamp_min(0) / dim).cpu().float(),
    )
