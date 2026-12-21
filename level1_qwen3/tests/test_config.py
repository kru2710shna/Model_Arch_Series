import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import MyQwen3Config
hf = AutoModelForCausalLM.from_pretrained("tiny_qwen3").eval()
cfg = MyQwen3Config.from_hf(hf.config)
sd = hf.state_dict()

# shapes I expect, using only my config
expected = {
    "model.embed_tokens.weight":                 (cfg.vocab_size, cfg.h),
    "model.layers.0.self_attn.q_proj.weight":    (cfg.n_heads * cfg.head_dim, cfg.h),
    "model.layers.0.self_attn.k_proj.weight":    (cfg.n_kv_heads * cfg.head_dim, cfg.h),
    "model.layers.0.self_attn.v_proj.weight":    (cfg.n_kv_heads * cfg.head_dim, cfg.h),
    "model.layers.0.self_attn.o_proj.weight":    (cfg.h, cfg.n_heads * cfg.head_dim),
    "model.layers.0.self_attn.q_norm.weight":    (cfg.head_dim,),
    "model.layers.0.mlp.gate_proj.weight":       (cfg.ffn_hidden, cfg.h),
    "model.layers.0.mlp.down_proj.weight":       (cfg.h, cfg.ffn_hidden),
    "model.norm.weight":                         (cfg.h,),
}

for name, shape in expected.items():
    print(name, "expected", shape, "real", tuple(sd[name].shape), "OK" if tuple(sd[name].shape) == shape else "WRONG")

# reference answer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
ids = tok("The cat sat on the", return_tensors="pt").input_ids
with torch.no_grad():
    logits = hf(ids).logits
print(ids, logits.shape)