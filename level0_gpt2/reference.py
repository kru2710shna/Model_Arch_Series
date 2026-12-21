from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

tok = GPT2Tokenizer.from_pretrained("gpt2")
hf = GPT2LMHeadModel.from_pretrained("gpt2").eval()     # downloads ~500 MB once

ids = tok("The cat sat on the", return_tensors="pt").input_ids
with torch.no_grad():
    logits = hf(ids).logits
    
for name, p in hf.state_dict().items():
    print(f"{name:45s} {tuple(p.shape)}")
    
print(ids, logits.shape)     