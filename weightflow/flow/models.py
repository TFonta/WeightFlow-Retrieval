"""Conditional velocity fields (DeepWeightFlow-style MLP, FiLM residual MLP) and WeightFlow.

Continuous-text adaptation of DeepWeightFlow's WeightSpaceFlowModel (MIT, see
Weights_Generation/LICENSE-DeepWeightFlow). Field state-dict keys and WeightFlow buffer
names are the checkpoint format; do not rename them.
"""

from pathlib import Path

import torch
from torch import nn

from weightflow.flow.matching import integrate, source
from weightflow.io import load_tensor

__all__ = [
    "Conditioning",
    "ConditionalMLP",
    "FilmBlock",
    "ResidualMLP",
    "WeightFlow",
    "checkpoint_path",
    "load_generator",
]


class Conditioning(nn.Module):
    def __init__(self, text_dim, config):
        super().__init__()
        t, q = config["time_embedding_dim"], config["text_condition_dim"]
        self.time = nn.Sequential(nn.Linear(1, t), nn.GELU(), nn.Linear(t, t))
        self.text = nn.Sequential(nn.Linear(text_dim, q), nn.GELU(), nn.Linear(q, q))
        self.width = t + q

    def forward(self, t, q):
        return torch.cat((self.time(t), self.text(q)), dim=-1)


class ConditionalMLP(nn.Module):
    def __init__(self, dim, text_dim, config):
        super().__init__()
        self.condition = Conditioning(text_dim, config)
        h = config["hidden_dim"]
        layers = []
        width = dim + self.condition.width
        for i, out in enumerate((h, h // 2, h)):
            layers.extend((nn.Linear(width, out), nn.LayerNorm(out), nn.GELU()))
            if i < 2:
                layers.append(nn.Dropout(config["dropout"]))
            width = out
        self.net = nn.Sequential(*layers, nn.Linear(h, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, t, q):
        return self.net(torch.cat((x, self.condition(t, q)), dim=-1))


class FilmBlock(nn.Module):
    def __init__(self, h, c, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(h)
        self.film = nn.Linear(c, 2 * h)
        self.mlp = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Dropout(dropout), nn.Linear(h, h))

    def forward(self, x, c):
        scale, shift = self.film(c).chunk(2, dim=-1)
        return x + self.mlp(self.norm(x) * (1 + scale) + shift)


class ResidualMLP(nn.Module):
    def __init__(self, dim, text_dim, config):
        super().__init__()
        h = config["hidden_dim"]
        self.condition = Conditioning(text_dim, config)
        self.input = nn.Linear(dim, h)
        self.blocks = nn.ModuleList(
            FilmBlock(h, self.condition.width, config["dropout"])
            for _ in range(config["residual_blocks"])
        )
        self.output = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, dim))

    def forward(self, x, t, q):
        c = self.condition(t, q)
        h = self.input(x)
        for block in self.blocks:
            h = block(h, c)
        return self.output(h)


class WeightFlow(nn.Module):
    """Conditional velocity field with reversible weight preprocessing.

    Buffers and field names form the checkpoint format. Keep preprocessing
    inside the model so generation always inverts the fitted training transform.
    """

    def __init__(self, config, text_dim, preprocessing):
        super().__init__()
        for name, value in preprocessing.items():
            self.register_buffer(name, value)
        self.config = config
        self.dim = self.components.shape[1] if hasattr(self, "components") else len(self.mean)
        architecture = {"deepweightflow_mlp": ConditionalMLP, "residual_mlp": ResidualMLP}[
            config["model"]["architecture"]
        ]
        self.field = architecture(self.dim, text_dim, config["model"])

    def encode(self, w, residual_input=False):
        """Map absolute weights (or precomputed residuals) into flow coordinates."""
        x = ((w if residual_input else w - self.origin) - self.mean) / self.scale
        return (x - self.pca_mean) @ self.components if hasattr(self, "components") else x

    def decode(self, x):
        """Invert optional PCA and normalization to recover absolute MLP weights."""
        if hasattr(self, "components"):
            x = x @ self.components.T + self.pca_mean
        return x * self.scale + self.mean + self.origin

    @torch.inference_mode()
    def generate(
        self,
        query_embeddings,
        num_samples=4,
        num_steps=50,
        solver="rk4",
        seed=None,
        initial_noise=None,
        trajectory=False,
    ):
        """Integrate noise conditioned on [B, D] queries and return [B, K, P] weights."""
        self.eval()
        if (
            num_samples < 1
            or query_embeddings.ndim != 2
            or not torch.isfinite(query_embeddings).all()
        ):
            raise ValueError("Expected finite [B,D] query embeddings and a positive sample count")
        conditioning = query_embeddings.to(self.mean).repeat_interleave(num_samples, dim=0)
        rng = (
            None if seed is None else torch.Generator(device=conditioning.device).manual_seed(seed)
        )
        shape = (len(conditioning), self.dim)
        if initial_noise is None:
            latent = source(
                shape, self.config["flow_matching"]["source_std"], conditioning.device, rng
            )
        else:
            if initial_noise.shape != shape:
                raise ValueError("initial_noise must have shape [B*K,latent_dim]")
            latent = initial_noise.to(conditioning)
        result = integrate(self.field, latent, conditioning, num_steps, solver, trajectory)
        final = result[0] if trajectory else result
        weights = self.decode(final).reshape(len(query_embeddings), num_samples, -1)
        if not torch.isfinite(weights).all():
            raise FloatingPointError("Nonfinite generated parameters")
        return (weights, result[1]) if trajectory else weights


def checkpoint_path(path):
    """A checkpoint file, or a run directory (meaning its ``best.pt``)."""
    path = Path(path).expanduser()
    return path / "best.pt" if path.is_dir() else path


def load_generator(path, device):
    ckpt = load_tensor(checkpoint_path(path))
    model = WeightFlow(ckpt["config"], ckpt["text_dim"], ckpt["preprocessing"])
    model.field.load_state_dict(ckpt["ema"])
    return model.to(device).eval(), ckpt
