import torch
from transformers import AutoModelForCausalLM
from config import MyQwen3Config
from mlp import SwiGLU

hf = AutoModelForCausalLM.from_pretrained("tiny_qwen3").eval()
cfg = MyQwen3Config.from_hf(hf.config)
hf_mlp = hf.model.layers[0].mlp

mine = SwiGLU(cfg)
mine.gate.weight.data.copy_(hf_mlp.gate_proj.weight)   # plain nn.Linear on both sides: no .T
mine.up.weight.data.copy_(hf_mlp.up_proj.weight)
mine.down.weight.data.copy_(hf_mlp.down_proj.weight)

x = torch.randn(1, 5, cfg.h)
with torch.no_grad():
    print("SwiGLU max diff:", (mine(x) - hf_mlp(x)).abs().max().item())