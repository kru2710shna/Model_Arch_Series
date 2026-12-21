import torch 
import torch.nn as nn
from attention import Attention
# from mlp import SwiGLU
from rmsnorm import RMSNorm
from moe import MoE

class Block(nn.Module):
    def __init__(self, cfg,layer_idx):        # 4 spaces in, two underscores on each side
        super().__init__()
        self.norm1 = RMSNorm(cfg.h, cfg.rms_eps)
        self.attn = Attention(cfg,layer_idx)
        self.norm2 = RMSNorm(cfg.h, cfg.rms_eps) 
        # self.mlp = MoE(cfg) if cfg.n_experts > 0 else SwiGLU(cfg)
        # self.mlp = SwiGLU(cfg)
        self.mlp = MoE(cfg) 
        
    def forward(self,x,cos,sin):
        x = x + self.attn(self.norm1(x), cos, sin) # First
        x = x + self.mlp(self.norm2(x))              # second (+)
        return x

        
           
        