import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # Why dim=-1 matters: it means "the last dimension", whatever the shape. So the same class works on:

        # (B, T, 64) for the block norms (width h)
        # (B, T, 4, 32) for QK-norm, where the last dim is one head (head_dim)`
        return x / rms * self.weight
