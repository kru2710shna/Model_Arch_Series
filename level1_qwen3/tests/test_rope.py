import torch
from transformers import AutoModelForCausalLM
from config import MyQwen3Config
from attention import Attention
from rope import rope_cos_sin

hf = AutoModelForCausalLM.from_pretrained("tiny_qwen3").eval()
cfg = MyQwen3Config.from_hf(hf.config)

B, T = 1, 5
x = torch.randn(B, T, cfg.h)

# 1. my cos/sin tables vs HF's
cos, sin = rope_cos_sin(cfg, T)
pos_ids = torch.arange(T).unsqueeze(0)                    # (1, T): positions 0..4
hf_cos, hf_sin = hf.model.rotary_emb(x, pos_ids)          # (1, T, head_dim)
print("cos max diff:", (cos - hf_cos[0]).abs().max().item())
print("sin max diff:", (sin - hf_sin[0]).abs().max().item())

# 2. full attention WITH RoPE vs HF
hf_attn = hf.model.layers[0].self_attn
torch.nn.init.normal_(hf_attn.q_norm.weight)
torch.nn.init.normal_(hf_attn.k_norm.weight)

mine = Attention(cfg)
for name in ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"]:
    getattr(mine, name).weight.data.copy_(getattr(hf_attn, name).weight)

mask = torch.full((T, T), float("-inf")).triu(1).view(1, 1, T, T)
with torch.no_grad():
    ref = hf_attn(x, position_embeddings=(hf_cos, hf_sin), attention_mask=mask)[0]
    print("Attention + RoPE max diff:", (mine(x, cos, sin) - ref).abs().max().item())