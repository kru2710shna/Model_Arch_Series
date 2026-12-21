import torch.nn as nn

from block import Block
from rmsnorm import RMSNorm
from rope import rope_cos_sin


class Qwen3(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.h)               # "Token embedding layer"
        # self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])   # the brown box, n_layers times
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])   # each block knows its index
        self.norm_f = RMSNorm(cfg.h, cfg.rms_eps)                                # "Final RMSNorm"
        self.head = nn.Linear(cfg.h, cfg.vocab_size, bias=False)                 # "Tied output layer"
        if cfg.tie_embeddings:
            self.head.weight = self.token_embedding.weight

    def forward(self, ids):
        B, T = ids.shape
        x = self.token_embedding(ids)                     # (B, T, h): no position embedding added!
        cos, sin = rope_cos_sin(self.cfg, T, ids.device)  # RoPE tables: computed ONCE, shared by every block
        for block in self.blocks:
            x = block(x, cos, sin)                        # (B, T, h)
        x = self.norm_f(x)
        return self.head(x)                               # (B, T, vocab_size)