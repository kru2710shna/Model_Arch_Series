import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import MyQwen3Config
from model import Qwen3
from load_hf import load_qwen3

hf = AutoModelForCausalLM.from_pretrained("tiny_qwen3_moe", experts_implementation="eager").eval()
cfg = MyQwen3Config.from_hf(hf.config)

# random norm weights (they all start at 1.0), so every copy is really tested
for name, p in hf.named_parameters():
    if "norm" in name:
        torch.nn.init.normal_(p)

mine = load_qwen3(Qwen3(cfg), hf).eval()

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
ids = tok("The cat sat on the", return_tensors="pt").input_ids

with torch.no_grad():
    my_logits = mine(ids)
    hf_logits = hf(ids).logits
print("float32 logits max diff:", (my_logits - hf_logits).abs().max().item())

# same next-token prediction? (random weights, so the word itself is nonsense)
print("mine predicts:", repr(tok.decode(my_logits[0, -1].argmax())))
print("HF   predicts:", repr(tok.decode(hf_logits[0, -1].argmax())))

# float64: the real proof
mine, hf = mine.double(), hf.double()
with torch.no_grad():
    d = (mine(ids) - hf(ids).logits).abs().max().item()
print("float64 logits max diff:", d)