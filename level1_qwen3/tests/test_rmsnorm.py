import torch
from transformers import AutoModelForCausalLM
from config import MyQwen3Config
from rmsnorm import RMSNorm

hf = AutoModelForCausalLM.from_pretrained("tiny_qwen3").eval()
cfg = MyQwen3Config.from_hf(hf.config)

# 1. the block norm ("RMSNorm 1" in the diagram), width h
hf_norm = hf.model.layers[0].input_layernorm
torch.nn.init.normal_(hf_norm.weight)          # random weights, so copying them is really tested

mine = RMSNorm(cfg.h, cfg.rms_eps)
mine.weight.data.copy_(hf_norm.weight)

x = torch.randn(1, 5, cfg.h)
with torch.no_grad():
    print("RMSNorm max diff:", (mine(x) - hf_norm(x)).abs().max().item())

# 2. QK-norm uses the same class, on one head (width head_dim)
hf_qn = hf.model.layers[0].self_attn.q_norm
torch.nn.init.normal_(hf_qn.weight)

mine_qn = RMSNorm(cfg.head_dim, cfg.rms_eps)
mine_qn.weight.data.copy_(hf_qn.weight)

q = torch.randn(1, 5, cfg.n_heads, cfg.head_dim)   # (B, T, heads, head_dim)
with torch.no_grad():
    print("QK-norm max diff:", (mine_qn(q) - hf_qn(q)).abs().max().item())