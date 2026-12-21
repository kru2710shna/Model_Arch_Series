import torch


def rope_cos_sin(cfg, T, device=None):
    """cos/sin tables for positions 0..T-1, shape (T, head_dim). No weights: pure math."""
    half = cfg.head_dim // 2
    # one rotation speed per pair of numbers: fast for the first pairs, very slow for the last
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, half, device=device).float() / half))
    pos = torch.arange(T, device=device).float()
    angles = torch.outer(pos, inv_freq)            # (T, half): angle = position * speed
    angles = torch.cat([angles, angles], dim=-1)   # (T, head_dim): same angle for both halves
    return angles.cos(), angles.sin()


def rotate_half(x):
    """Split the last dim into halves [a, b] and return [-b, a]."""
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


def apply_rope(x, cos, sin):
    """Rotate every head of x (B, heads, T, head_dim) by its token's position."""
    return x * cos + rotate_half(x) * sin