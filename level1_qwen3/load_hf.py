def load_block(mine, theirs):
    """Copy one HF decoder layer into my Block. Plain nn.Linear everywhere: no .T"""
    mine.norm1.weight.data.copy_(theirs.input_layernorm.weight)
    mine.norm2.weight.data.copy_(theirs.post_attention_layernorm.weight)
    for name in ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"]:
        getattr(mine.attn, name).weight.data.copy_(getattr(theirs.self_attn, name).weight)
    mine.mlp.gate.weight.data.copy_(theirs.mlp.gate_proj.weight)
    mine.mlp.up.weight.data.copy_(theirs.mlp.up_proj.weight)
    mine.mlp.down.weight.data.copy_(theirs.mlp.down_proj.weight)


def load_qwen3(mine, hf):
    """Copy a whole HF Qwen3 into my Qwen3."""
    mine.token_embedding.weight.data.copy_(hf.model.embed_tokens.weight)
    for my_block, hf_block in zip(mine.blocks, hf.model.layers):
        load_block(my_block, hf_block)
    mine.norm_f.weight.data.copy_(hf.model.norm.weight)
    # head: nothing to load when tied (it IS token_embedding); otherwise copy it
    if not mine.cfg.tie_embeddings:
        mine.head.weight.data.copy_(hf.lm_head.weight)
    return mine