def load_block(mine, theirs):
    """Copy one HF decoder layer into my Block. Plain nn.Linear everywhere: no .T"""
    mine.norm1.weight.data.copy_(theirs.input_layernorm.weight)
    mine.norm2.weight.data.copy_(theirs.post_attention_layernorm.weight)
    for name in ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"]:
        getattr(mine.attn, name).weight.data.copy_(getattr(theirs.self_attn, name).weight)
    if hasattr(theirs.mlp, "experts"):
        load_moe(mine.mlp, theirs.mlp)
    else:
        mine.mlp.gate.weight.data.copy_(theirs.mlp.gate_proj.weight)
        mine.mlp.up.weight.data.copy_(theirs.mlp.up_proj.weight)
        mine.mlp.down.weight.data.copy_(theirs.mlp.down_proj.weight)

def load_qwen3(mine, hf):
    """Copy a whole HF Qwen3 (dense or MoE) into my Qwen3."""
    mine.token_embedding.weight.data.copy_(hf.model.embed_tokens.weight)
    for my_block, hf_block in zip(mine.blocks, hf.model.layers):
        load_block(my_block, hf_block)
    mine.norm_f.weight.data.copy_(hf.model.norm.weight)
    # head: nothing to load when tied (it IS token_embedding); otherwise copy it
    if not mine.cfg.tie_embeddings:
        mine.head.weight.data.copy_(hf.lm_head.weight)
    return mine

# def load_moe(mine, theirs):
#     """HF stacks all experts in 3-D tensors; slice out expert e and split its fused gate+up."""
#     mine.router.weight.data.copy_(theirs.gate.weight)                  # (n_experts, h)
#     for e, expert in enumerate(mine.experts):
#         gate, up = theirs.experts.gate_up_proj[e].chunk(2, dim=0)      # (2*ffn, h) -> 2 x (ffn, h)
#         expert.gate.weight.data.copy_(gate)
#         expert.up.weight.data.copy_(up)
#         expert.down.weight.data.copy_(theirs.experts.down_proj[e])     # (h, ffn)
        
        
def load_moe(mine, theirs):
    """GPT-OSS experts: stored (in, out) -> needs .T, and gate/up INTERLEAVED (even/odd columns)."""
    mine.router.weight.data.copy_(theirs.router.weight)
    mine.router.bias.data.copy_(theirs.router.bias)
    for e, expert in enumerate(mine.experts):
        W = theirs.experts.gate_up_proj[e]          # (h, 2*ffn) = (in, out)
        b = theirs.experts.gate_up_proj_bias[e]     # (2*ffn,)
        expert.gate.weight.data.copy_(W[:, ::2].T)  # even columns = gate, .T -> (ffn, h)
        expert.up.weight.data.copy_(W[:, 1::2].T)   # odd columns  = up
        expert.gate.bias.data.copy_(b[::2])
        expert.up.bias.data.copy_(b[1::2])
        expert.down.weight.data.copy_(theirs.experts.down_proj[e].T)   # (ffn, h) -> (h, ffn)
        expert.down.bias.data.copy_(theirs.experts.down_proj_bias[e])


def load_block(mine, theirs):
    """One GPT-OSS decoder layer: norms, attention (weights + biases + sinks), MoE."""
    mine.norm1.weight.data.copy_(theirs.input_layernorm.weight)
    mine.norm2.weight.data.copy_(theirs.post_attention_layernorm.weight)
    for name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
        getattr(mine.attn, name).weight.data.copy_(getattr(theirs.self_attn, name).weight)
        getattr(mine.attn, name).bias.data.copy_(getattr(theirs.self_attn, name).bias)
    mine.attn.sinks.data.copy_(theirs.self_attn.sinks)
    load_moe(mine.mlp, theirs.mlp)


def load_gpt_oss(mine, hf):
    """Whole model: embedding, every block, final norm, untied head."""
    mine.token_embedding.weight.data.copy_(hf.model.embed_tokens.weight)
    for my_block, hf_block in zip(mine.blocks, hf.model.layers):
        load_block(my_block, hf_block)
    mine.norm_f.weight.data.copy_(hf.model.norm.weight)
    if not mine.cfg.tie_embeddings:
        mine.head.weight.data.copy_(hf.lm_head.weight)
    return mine

