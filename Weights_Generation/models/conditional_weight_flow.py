"""Continuous-text adaptation of DeepWeightFlow's WeightSpaceFlowModel (MIT)."""

import torch
from torch import nn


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
