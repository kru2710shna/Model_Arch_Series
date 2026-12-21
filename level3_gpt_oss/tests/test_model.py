import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import MyGptOssConfig
from model import Qwen3 as Model          # same model class as Levels 1-2; the blocks inside changed
from load_hf import load_gpt_oss

hf = AutoModelForCausalLM.from_pretrained("tiny_gpt_oss", experts_implementation="eager").eval()
cfg = MyGptOssConfig.from_hf(hf.config)

# norms start at 1, biases at 0, sinks near 0: randomize all of them, so every copy is tested
for name, p in hf.named_parameters():
    if "norm" in name or "bias" in name or "sinks" in name:
        torch.nn.init.normal_(p)

mine = load_gpt_oss(Model(cfg), hf).eval()

tok = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
ids = tok("The cat sat on the mat because it was warm and sunny", return_tensors="pt").input_ids
print("tokens:", ids.shape[1], "(more than the window of", cfg.sliding_window, ")")

with torch.no_grad():
    my_logits = mine(ids)
    hf_logits = hf(ids).logits
print("float32 logits max diff:", (my_logits - hf_logits).abs().max().item())
print("mine predicts:", repr(tok.decode(my_logits[0, -1].argmax())))
print("HF   predicts:", repr(tok.decode(hf_logits[0, -1].argmax())))

mine, hf = mine.double(), hf.double()
with torch.no_grad():
    d = (mine(ids) - hf(ids).logits).abs().max().item()
print("float64 logits max diff:", d)