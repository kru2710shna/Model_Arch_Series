import torch
from transformers import AutoModelForCausalLM
from config import MyGptOssConfig
from attention import Attention

hf = AutoModelForCausalLM.from_pretrained("tiny_gpt_oss", experts_implementation="eager").eval()
cfg = MyGptOssConfig.from_hf(hf.config)

B, T = 1, 10                                   # 10 tokens > window of 4, so the window matters
x = torch.randn(B, T, cfg.h)
pos_ids = torch.arange(T).unsqueeze(0)
cos, sin = hf.model.rotary_emb(x, pos_ids)     # HF's RoPE tables for now (our YaRN is step 3)
# gpt-oss's HF tables are HALF width (head_dim/2); ours repeat them for both halves
my_cos, my_sin = torch.cat([cos[0], cos[0]], -1), torch.cat([sin[0], sin[0]], -1)

for layer_idx in [0, 1]:                       # layer 0 = sliding, layer 1 = full
    hf_attn = hf.model.layers[layer_idx].self_attn
    # sinks and biases start near 0: randomize them, so a missed copy fails
    torch.nn.init.normal_(hf_attn.sinks)
    for name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
        torch.nn.init.normal_(getattr(hf_attn, name).bias)

    mine = Attention(cfg, layer_idx)
    for name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
        getattr(mine, name).weight.data.copy_(getattr(hf_attn, name).weight)
        getattr(mine, name).bias.data.copy_(getattr(hf_attn, name).bias)
    mine.sinks.data.copy_(hf_attn.sinks)

    # HF's attention takes its mask from outside: build the right one for this layer
    i, j = torch.arange(T).view(T, 1), torch.arange(T).view(1, T)
    allowed = j <= i
    if cfg.layer_types[layer_idx] == "sliding_attention":
        allowed = allowed & (i - j < cfg.sliding_window)
    mask = torch.zeros(T, T).masked_fill(~allowed, float("-inf")).view(1, 1, T, T)

    with torch.no_grad():
        ref = hf_attn(x, position_embeddings=(cos, sin), attention_mask=mask)[0]
        d = (mine(x, my_cos, my_sin) - ref).abs().max().item()
    print(f"layer {layer_idx} ({cfg.layer_types[layer_idx]}): max diff {d:.2e}")