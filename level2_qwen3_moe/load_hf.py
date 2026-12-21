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

def load_moe(mine, theirs):
    """HF stacks all experts in 3-D tensors; slice out expert e and split its fused gate+up."""
    mine.router.weight.data.copy_(theirs.gate.weight)                  # (n_experts, h)
    for e, expert in enumerate(mine.experts):
        gate, up = theirs.experts.gate_up_proj[e].chunk(2, dim=0)      # (2*ffn, h) -> 2 x (ffn, h)
        expert.gate.weight.data.copy_(gate)
        expert.up.weight.data.copy_(up)
        expert.down.weight.data.copy_(theirs.experts.down_proj[e])     # (h, ffn)