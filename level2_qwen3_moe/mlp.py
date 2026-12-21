import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, cfg,fn_hidden=None):
        super().__init__()
        
        ffn = fn_hidden or cfg.ffn_hidden # # experts pass their own (smaller) width 
        # GATE
        self.gate = nn.Linear(cfg.h, ffn, bias=False) # h -> ffn: how much to let through
        
        # Linear Layer
        self.up = nn.Linear(cfg.h, ffn, bias=False) # h -> ffn: the content
        
        # Linear Layer
        self.down = nn.Linear(ffn, cfg.h, bias=False)   # ffn -> h: back to hidden size
    
    def forward(self,x):
        g = self.gate(x)        # 1. gate:  (B, T, 64)  → (B, T, 192)
        g = F.silu(g)           # 2. SiLU on the gate only
        u = self.up(x)          # 3. up:    (B, T, 64)  → (B, T, 192)   (same x, separate weights)
        y = g * u               # 4. ⊗ multiply them, number by number: (B, T, 192)
        return self.down(y)     # 5. down:  (B, T, 192) → (B, T, 64)
    