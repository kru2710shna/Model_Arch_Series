from transformers import GPT2LMHeadModel


def load_block(mine, theirs):
    mine.ln1.weight.data.copy_(theirs.ln_1.weight)
    mine.ln1.bias.data.copy_(theirs.ln_1.bias)
    mine.attn.qkv.weight.data.copy_(theirs.attn.c_attn.weight.T)
    mine.attn.qkv.bias.data.copy_(theirs.attn.c_attn.bias)
    mine.attn.proj.weight.data.copy_(theirs.attn.c_proj.weight.T)
    mine.attn.proj.bias.data.copy_(theirs.attn.c_proj.bias)
    mine.ln2.weight.data.copy_(theirs.ln_2.weight)
    mine.ln2.bias.data.copy_(theirs.ln_2.bias)
    mine.mlp.fc_a.weight.data.copy_(theirs.mlp.c_fc.weight.T)
    mine.mlp.fc_a.bias.data.copy_(theirs.mlp.c_fc.bias)
    mine.mlp.fc_b.weight.data.copy_(theirs.mlp.c_proj.weight.T)
    mine.mlp.fc_b.bias.data.copy_(theirs.mlp.c_proj.bias)


def load_gpt2(me):
    """Copy OpenAI's GPT-2 weights into your model, then free HF's copy."""
    hf = GPT2LMHeadModel.from_pretrained("gpt2")
    me.token_embedding.weight.data.copy_(hf.transformer.wte.weight)
    me.position_embedding.weight.data.copy_(hf.transformer.wpe.weight)
    for mine, theirs in zip(me.blocks, hf.transformer.h):
        load_block(mine, theirs)
    me.ln_f.weight.data.copy_(hf.transformer.ln_f.weight)
    me.ln_f.bias.data.copy_(hf.transformer.ln_f.bias)
    del hf  # free ~500 MB of RAM; head is tied to token_embedding, nothing to load
    return me