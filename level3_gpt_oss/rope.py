import math
import torch


def yarn_inv_freq(cfg, device=None):
    """YaRN: keep fast-spinning pairs, slow down slow-spinning pairs by `factor`, blend in between."""
    s = cfg.rope_scaling
    dim, base = cfg.head_dim, cfg.rope_theta
    factor = s["factor"]                                    # 32: stretch 4k -> 128k
    orig_len = s["original_max_position_embeddings"]        # 4096: the context it was trained on
    beta_fast, beta_slow = s.get("beta_fast", 32), s.get("beta_slow", 1)

    pos_freqs = base ** (torch.arange(0, dim, 2, device=device).float() / dim)
    extrapolation = 1.0 / pos_freqs               # original speeds (kept for fast pairs)
    interpolation = 1.0 / (factor * pos_freqs)    # slowed down by `factor` (used for slow pairs)

    # which pair index completes `rotations` full turns over the original context length?
    def pair_for(rotations):
        return dim * math.log(orig_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

    low, high = pair_for(beta_fast), pair_for(beta_slow)   # pairs below `low` spin fast, above `high` slow
    if s.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, dim - 1)
    if low == high:
        high += 0.001

    # ramp: 0 for pairs before `low`, 1 for pairs after `high`, linear in between
    ramp = ((torch.arange(dim // 2, device=device).float() - low) / (high - low)).clamp(0, 1)
    keep = 1 - ramp                                         # 1 = keep original speed, 0 = fully slowed
    return interpolation * (1 - keep) + extrapolation * keep


def rope_cos_sin(cfg, T, device=None):
    """cos/sin tables for positions 0..T-1, shape (T, head_dim)."""
    scaling = getattr(cfg, "rope_scaling", None)
    if scaling and scaling.get("rope_type") == "yarn":
        inv_freq = yarn_inv_freq(cfg, device)
        attn_factor = scaling.get("attention_factor") or (0.1 * math.log(scaling["factor"]) + 1.0)
    else:                                                   # plain RoPE (Level 1)
        half = cfg.head_dim // 2
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, half, device=device).float() / half))
        attn_factor = 1.0
    pos = torch.arange(T, device=device).float()
    angles = torch.outer(pos, inv_freq)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos() * attn_factor, angles.sin() * attn_factor   # YaRN also scales cos/sin


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


def apply_rope(x, cos, sin):
    return x * cos + rotate_half(x) * sin