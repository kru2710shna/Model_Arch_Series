import torch
from transformers import AutoModelForCausalLM
from config import MyQwen3Config
from attention import Attention

hf = AutoModelForCausalLM.from_pretrained("tiny_qwen3").eval()
cfg = MyQwen3Config.from_hf(hf.config)
hf_attn = hf.model.layers[0].self_attn

# random norm weights, so copying them is really tested
torch.nn.init.normal_(hf_attn.q_norm.weight)
torch.nn.init.normal_(hf_attn.k_norm.weight)

mine = Attention(cfg)
for name in ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"]:
    getattr(mine, name).weight.data.copy_(getattr(hf_attn, name).weight)

B, T = 1, 5
x = torch.randn(B, T, cfg.h)

# HF's attention needs two extra inputs that the full model normally makes for it:
# 1. RoPE's cos/sin. cos=1, sin=0 means "rotate by 0 degrees" = RoPE switched off.
cos = torch.ones(B, T, cfg.head_dim)
sin = torch.zeros(B, T, cfg.head_dim)
# 2. the causal mask, as numbers ADDED to the scores: 0 = allowed, -inf = blocked
mask = torch.full((T, T), float("-inf")).triu(1).view(1, 1, T, T)

with torch.no_grad():
    ref = hf_attn(x, position_embeddings=(cos, sin), attention_mask=mask)[0]
    print("Attention (no RoPE) max diff:", (mine(x, cos[0], sin[0]) - ref).abs().max().item())
    