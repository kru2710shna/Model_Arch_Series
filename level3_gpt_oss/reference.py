"""Build a TINY GPT-OSS with random weights and save it as our ground truth."""
import torch
from transformers import AutoConfig, AutoModelForCausalLM

# 1. real gpt-oss-20b config (a few KB; no weights downloaded)
hf_cfg = AutoConfig.from_pretrained("openai/gpt-oss-20b")

# the real weights ship 4-bit quantized (mxfp4); our tiny random model must be plain float32
if hasattr(hf_cfg, "quantization_config"):
    del hf_cfg.quantization_config

# 2. shrink it, keeping every feature
hf_cfg.num_hidden_layers = 2          # layer 0 = sliding window, layer 1 = full attention
hf_cfg.layer_types = hf_cfg.layer_types[:2]
hf_cfg.hidden_size = 64
hf_cfg.num_attention_heads = 4
hf_cfg.num_key_value_heads = 2
hf_cfg.head_dim = 32
hf_cfg.num_local_experts = 4
hf_cfg.num_experts_per_tok = 2
hf_cfg.intermediate_size = 48
hf_cfg.sliding_window = 4             # tiny window, so a 10-token test actually uses it

# 3. random weights, fixed seed, eager attention + eager experts, float32
torch.manual_seed(0)
hf = AutoModelForCausalLM.from_config(
    hf_cfg, attn_implementation="eager", experts_implementation="eager", dtype=torch.float32
).eval()
hf.save_pretrained("tiny_gpt_oss")

print("layer types:", hf.config.layer_types, " window:", hf.config.sliding_window)
print("params:", sum(p.numel() for p in hf.parameters()))
for name, p in hf.state_dict().items():
    print(f"{name:50s} {tuple(p.shape)}")