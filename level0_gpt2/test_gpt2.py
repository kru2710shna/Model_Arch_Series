import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from my_gpt2 import GPT2, GPT2Config
from my_gpt2 import MLP
from my_gpt2 import Attention

tok = GPT2Tokenizer.from_pretrained("gpt2")
hf = GPT2LMHeadModel.from_pretrained("gpt2").eval()
ids = tok("The cat sat on the", return_tensors="pt").input_ids
hf_mlp = hf.transformer.h[0].mlp            # HF's MLP from block 0


me = GPT2(GPT2Config()).eval()
me.token_embedding.weight.data.copy_(hf.transformer.wte.weight)
me.position_embedding.weight.data.copy_(hf.transformer.wpe.weight)

with torch.no_grad():
    hf_out = hf(ids, output_hidden_states=True).hidden_states[0]
    pos = torch.arange(ids.shape[1])
    my_out = me.token_embedding(ids) + me.position_embedding(pos)   # embeddings only

print("Embedding max diff:", (my_out - hf_out).abs().max().item())


mlp = MLP(GPT2Config()).eval()
mlp.fc_a.weight.data.copy_(hf_mlp.c_fc.weight.T)
mlp.fc_a.bias.data.copy_(hf_mlp.c_fc.bias)
mlp.fc_b.weight.data.copy_(hf_mlp.c_proj.weight.T)
mlp.fc_b.bias.data.copy_(hf_mlp.c_proj.bias)

print("DEBUG STEP")
print("*****")
print("mine:", mlp.fc_a.weight.shape)  # DEBUG STEP 
print("HF:  ", hf_mlp.c_fc.weight.shape)  # DEBUG STEP 
print("activation used by GPT " , hf.config.activation_function)  # DEBUG STEP 
print("*****")


x = torch.randn(1, 5, 768)                  # fake input, same for both
with torch.no_grad():
    print("MLP max diff:", (mlp(x) - hf_mlp(x)).abs().max().item())
    

attn = Attention(GPT2Config()).eval()
hf_attn = hf.transformer.h[0].attn

attn.qkv.weight.data.copy_(hf_attn.c_attn.weight.T)
attn.qkv.bias.data.copy_(hf_attn.c_attn.bias)
attn.proj.weight.data.copy_(hf_attn.c_proj.weight.T)
attn.proj.bias.data.copy_(hf_attn.c_proj.bias)

captured = {}
def grab(module, args, output):
    captured["out"] = output[0]                  # HF returns a tuple; [0] is the output
hf_attn.register_forward_hook(grab)

with torch.no_grad():
    hs = hf(ids, output_hidden_states=True).hidden_states
    x = hf.transformer.h[0].ln_1(hs[0])          # exact input HF's attention saw
    my_y = attn(x)

print("Attention max diff:", (my_y - captured["out"]).abs().max().item())


print(hf.config.layer_norm_epsilon)
from my_gpt2 import Block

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

blk = Block(GPT2Config()).eval()
load_block(blk, hf.transformer.h[0])

with torch.no_grad():
    my_b = blk(hs[0])

print("Block max diff:", (my_b - hs[1]).abs().max().item())



def load_gpt2(me, hf):
    me.token_embedding.weight.data.copy_(hf.transformer.wte.weight)
    me.position_embedding.weight.data.copy_(hf.transformer.wpe.weight)
    for mine, theirs in zip(me.blocks, hf.transformer.h):
        load_block(mine, theirs)
    me.ln_f.weight.data.copy_(hf.transformer.ln_f.weight)
    me.ln_f.bias.data.copy_(hf.transformer.ln_f.bias)
    # head: nothing to load, it's tied to token_embedding

me = GPT2(GPT2Config()).eval()
load_gpt2(me, hf)

with torch.no_grad():
    my_logits = me(ids)
    hf_logits = hf(ids).logits

print("float32 logits max diff:", (my_logits - hf_logits).abs().max().item())

# same next-token prediction?
print("mine predicts:", repr(tok.decode(my_logits[0, -1].argmax())))
print("HF   predicts:", repr(tok.decode(hf_logits[0, -1].argmax())))

# float64: the real proof
me, hf = me.double(), hf.double()
with torch.no_grad():
    d = (me(ids) - hf(ids).logits).abs().max().item()
print("float64 logits max diff:", d)