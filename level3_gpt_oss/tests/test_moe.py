import torch
from transformers import AutoModelForCausalLM
from config import MyGptOssConfig
from moe import MoE
from load_hf import load_moe

hf = AutoModelForCausalLM.from_pretrained("tiny_gpt_oss", experts_implementation="eager").eval()
cfg = MyGptOssConfig.from_hf(hf.config)
hf_moe = hf.model.layers[0].mlp

# expert biases start at 0: randomize them, so a missed bias copy fails
torch.nn.init.normal_(hf_moe.experts.gate_up_proj_bias)
torch.nn.init.normal_(hf_moe.experts.down_proj_bias)

mine = MoE(cfg)
load_moe(mine, hf_moe)

# big inputs, so the clamp at 7 actually triggers (tiny random weights stay far below 7)
x = 100 * torch.randn(1, 5, cfg.h)

with torch.no_grad():
    gate_up = x.view(-1, cfg.h) @ hf_moe.experts.gate_up_proj[0]
    print("largest gate/up value before clamp:", gate_up.abs().max().item())

    _, hf_weights, hf_idx = hf_moe.router(x.view(-1, cfg.h))
    top, my_idx = mine.router(x.view(-1, cfg.h)).topk(cfg.top_k, dim=-1)
    print("same experts:", torch.equal(my_idx, hf_idx))
    print("router weights max diff:", (torch.softmax(top, -1) - hf_weights).abs().max().item())

    hf_out = hf_moe(x)[0]          # GPT-OSS's MLP returns (output, router_scores)
    print("MoE max diff:", (mine(x) - hf_out).abs().max().item())