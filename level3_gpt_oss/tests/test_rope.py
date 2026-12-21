import torch
from transformers import AutoModelForCausalLM
from config import MyGptOssConfig
from rope import rope_cos_sin

hf = AutoModelForCausalLM.from_pretrained("tiny_gpt_oss", experts_implementation="eager").eval()
cfg = MyGptOssConfig.from_hf(hf.config)
print("rope settings:", cfg.rope_scaling)

T = 10
x = torch.randn(1, T, cfg.h)
hf_cos, hf_sin = hf.model.rotary_emb(x, torch.arange(T).unsqueeze(0))   # (1, T, head_dim/2)
hf_cos = torch.cat([hf_cos[0], hf_cos[0]], -1)                         # to our full-width format
hf_sin = torch.cat([hf_sin[0], hf_sin[0]], -1)

cos, sin = rope_cos_sin(cfg, T)
print("cos max diff:", (cos - hf_cos).abs().max().item())
print("sin max diff:", (sin - hf_sin).abs().max().item())