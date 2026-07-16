from __future__ import annotations

import torch
from torch import nn


class ConditionedPlannerMLP(nn.Module):
    """Small learned low-resolution occupancy planner.

    This is intentionally lightweight for P5-HR remediation: it maps explicit
    building conditions to a 16^3 structural occupancy plan. It is a real
    learned generator path and replaces the rule planner in G5' evaluation, but
    it is still not the final VQ-VAE + masked Transformer architecture.
    """

    def __init__(self, condition_dim: int, hidden_dim: int = 256, size: int = 16):
        super().__init__()
        self.condition_dim = int(condition_dim)
        self.size = int(size)
        self.net = nn.Sequential(
            nn.Linear(self.condition_dim, int(hidden_dim)),
            nn.SiLU(inplace=True),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(inplace=True),
            nn.Linear(int(hidden_dim), self.size * self.size * self.size),
        )

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        logits = self.net(condition)
        return logits.view(condition.shape[0], 1, self.size, self.size, self.size)
