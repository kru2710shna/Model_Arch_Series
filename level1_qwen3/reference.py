"""Build a TINY Qwen3-MoE with random weights and save it as our ground truth."""
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from config import MyQwen3Config

# 1. real Qwen3-30B-A3B config (a few KB; no weights downloaded)
hf_cfg = AutoConfig.from_pretrained("Qwen/Qwen3-30B-A3B")

# 2. shrink it: same as Level 1 ...
hf_cfg.num_hidden_layers = 2
hf_cfg.hidden_size = 64
hf_cfg.num_attention_heads = 4
hf_cfg.num_key_value_heads = 2
hf_cfg.head_dim = 32
hf_cfg.max_position_embeddings = 256
if getattr(hf_cfg, "layer_types", None):
    hf_cfg.layer_types = hf_cfg.layer_types[: hf_cfg.num_hidden_layers]
# ... plus the MoE part: 4 small experts, each token uses 2
hf_cfg.num_experts = 4
hf_cfg.num_experts_per_tok = 2
hf_cfg.moe_intermediate_size = 48
hf_cfg.mlp_only_layers = []         # every layer is an MoE layer

# 3. random weights, fixed seed, eager attention, float32
torch.manual_seed(0)
hf = AutoModelForCausalLM.from_config(hf_cfg, attn_implementation="eager", dtype=torch.float32).eval()
hf.save_pretrained("tiny_qwen3_moe")

# 4. our config, built from the same numbers
cfg = MyQwen3Config.from_hf(hf.config)
print(cfg)
print("params:", sum(p.numel() for p in hf.parameters()))

# 5. the parts list
for name, p in hf.state_dict().items():
    print(f"{name:50s} {tuple(p.shape)}")