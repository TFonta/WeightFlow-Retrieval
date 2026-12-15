import torch
from torch import nn
from Weights_Generation.flow_matching.objectives import source
from Weights_Generation.flow_matching.solvers import integrate
from Weights_Generation.models.conditional_weight_flow import ConditionalMLP
from Weights_Generation.models.residual_weight_flow import ResidualMLP


class WeightFlow(nn.Module):
    def __init__(self, config, text_dim, preprocessing):
        super().__init__()
        for k, v in preprocessing.items():
            self.register_buffer(k, v)
        self.config = config
        self.dim = self.components.shape[1] if hasattr(self, "components") else len(self.mean)
        cls = {"deepweightflow_mlp": ConditionalMLP, "residual_mlp": ResidualMLP}[
            config["model"]["architecture"]
        ]
        self.field = cls(self.dim, text_dim, config["model"])

    def encode(self, w, residual_input=False):
        x = ((w if residual_input else w - self.origin) - self.mean) / self.scale
        return (x - self.pca_mean) @ self.components if hasattr(self, "components") else x

    def decode(self, x):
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
        self.eval()
        if (
            num_samples < 1
            or query_embeddings.ndim != 2
            or not torch.isfinite(query_embeddings).all()
        ):
            raise ValueError("Expected finite [B,D] query embeddings and a positive sample count")
        q = query_embeddings.to(self.mean).repeat_interleave(num_samples, dim=0)
        rng = None if seed is None else torch.Generator(device=q.device).manual_seed(seed)
        shape = (len(q), self.dim)
        if initial_noise is None:
            x = source(shape, self.config["flow_matching"]["source_std"], q.device, rng)
        else:
            if initial_noise.shape != shape:
                raise ValueError("initial_noise must have shape [B*K,latent_dim]")
            x = initial_noise.to(q)
        result = integrate(self.field, x, q, num_steps, solver, trajectory)
        final = result[0] if trajectory else result
        w = self.decode(final).reshape(len(query_embeddings), num_samples, -1)
        if not torch.isfinite(w).all():
            raise FloatingPointError("Nonfinite generated parameters")
        return (w, result[1]) if trajectory else w
