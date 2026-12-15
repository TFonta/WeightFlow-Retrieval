from torch import nn


class RetrievalMLP(nn.Module):
    def __init__(self, embedding_dim=512, hidden_dims=(16, 8)):
        super().__init__()
        layers = []
        for width in hidden_dims:
            if width < 1:
                raise ValueError("Hidden widths must be positive")
            layers.extend([nn.Linear(embedding_dim, width), nn.GELU()])
            embedding_dim = width
        self.net = nn.Sequential(*layers, nn.Linear(embedding_dim, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)
