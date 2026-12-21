import torch
from transformers import AutoModelForCausalLM
from config import MyQwen3Config
from block import Block
from rope import rope_cos_sin

hf = AutoModelForCausalLM.from_pretrained("tiny_qwen3").eval()
cfg = MyQwen3Config.from_hf(hf.config)

# random norm weights (they all start at 1.0), so every copy below is really tested
for name, p in hf.named_parameters():
    if "norm" in name:
        torch.nn.init.normal_(p)


def load_block(mine, theirs):
    """Copy one HF decoder layer into my Block. Plain nn.Linear everywhere: no .T"""
    mine.norm1.weight.data.copy_(theirs.input_layernorm.weight)
    mine.norm2.weight.data.copy_(theirs.post_attention_layernorm.weight)
    for name in ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"]:
        getattr(mine.attn, name).weight.data.copy_(getattr(theirs.self_attn, name).weight)
    mine.mlp.gate.weight.data.copy_(theirs.mlp.gate_proj.weight)
    mine.mlp.up.weight.data.copy_(theirs.mlp.up_proj.weight)
    mine.mlp.down.weight.data.copy_(theirs.mlp.down_proj.weight)


mine = Block(cfg)
load_block(mine, hf.model.layers[0])

ids = torch.randint(0, cfg.vocab_size, (1, 5))   # any 5 token ids
cos, sin = rope_cos_sin(cfg, ids.shape[1])

with torch.no_grad():
    hs = hf(ids, output_hidden_states=True).hidden_states
    # hs[0] = input to block 0 (the embeddings), hs[1] = HF's output of block 0
    print("Block max diff:", (mine(hs[0], cos, sin) - hs[1]).abs().max().item())