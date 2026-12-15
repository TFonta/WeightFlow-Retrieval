from torch import nn
from Weights_Generation.models.conditional_weight_flow import Conditioning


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
