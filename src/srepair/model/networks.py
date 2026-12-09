"""Small CPU-friendly smoke baseline; not a reconstruction of the legacy model."""
import torch
from torch import nn

class RepairNet(nn.Module):
    """Point features + fixed geometric-neighbor means + global max context."""
    def __init__(self, input_dim=9, width=48, hidden=64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, width), nn.ReLU(), nn.Linear(width, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        h = self.encoder(x)
        g = h.amax(dim=1, keepdim=True).expand(-1, h.shape[1], -1)
        return self.head(torch.cat([h, g], dim=-1)).squeeze(-1)


class ResidualRepairNet(RepairNet):
    """Logit residual on raw prompt, with zero-initialized final correction layer.

    The fixed clamp avoids infinite logits. Invisible prompt=0 remains background
    prior (epsilon), matching the raw mask; visibility channels remain available.
    """
    def __init__(self, epsilon=0.01, input_dim=9, width=48, hidden=64):
        super().__init__(input_dim, width, hidden)
        self.epsilon = epsilon
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        p = x[..., 3].clamp(self.epsilon, 1-self.epsilon)
        return torch.logit(p) + super().forward(x)
