import torch
from transformers import AutoModelForCausalLM
from config import MyQwen3Config
from moe import MoE
from load_hf import load_moe

hf = AutoModelForCausalLM.from_pretrained("tiny_qwen3_moe").eval()
cfg = MyQwen3Config.from_hf(hf.config)
hf_moe = hf.model.layers[0].mlp

mine = MoE(cfg)
load_moe(mine, hf_moe)

x = torch.randn(1, 5, cfg.h)
with torch.no_grad():
    # 1. did both routers pick the same experts with the same weights?
    _, hf_weights, hf_idx = hf_moe.gate(x.view(-1, cfg.h))
    probs = torch.softmax(mine.router(x.view(-1, cfg.h)), dim=-1)
    my_weights, my_idx = probs.topk(cfg.top_k, dim=-1)
    my_weights = my_weights / my_weights.sum(dim=-1, keepdim=True)
    print("experts chosen (mine):", my_idx.tolist())
    print("same experts:", torch.equal(my_idx, hf_idx))
    print("router weights max diff:", (my_weights - hf_weights).abs().max().item())
    t = x.view(-1, cfg.h)[:1]                                   # one token
    gu = hf_moe.experts.gate_up_proj[0]                         # HF expert 0
    g, u = (t @ gu.T).chunk(2, dim=-1)
    hf_e0 = (torch.nn.functional.silu(g) * u) @ hf_moe.experts.down_proj[0].T
    print("expert 0 alone diff:", (mine.experts[0](t) - hf_e0).abs().max().item())
    # 2. the whole MoE block
    print("MoE max diff:", (mine(x) - hf_moe(x)).abs().max().item())