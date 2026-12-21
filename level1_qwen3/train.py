import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import MyQwen3Config
from model import Qwen3
from load_hf import load_qwen3

# ---------------- settings ----------------
DATA_FILE = "../level0_gpt2/data.txt"
B = 8            # sequences per batch
T = 64           # tokens per sequence
STEPS = 300      # training steps
LR = 1e-3        # bigger than GPT-2's 1e-4: we train a tiny RANDOM model from scratch
PROMPT = "Tensor parallelism"
torch.manual_seed(0)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)

# ---------------- data ----------------
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
data = torch.tensor(tok(open(DATA_FILE).read()).input_ids)
print("tokens in file:", len(data))


def get_batch():
    starts = torch.randint(len(data) - T - 1, (B,))
    x = torch.stack([data[s : s + T] for s in starts])          # input tokens (B, T)
    y = torch.stack([data[s + 1 : s + T + 1] for s in starts])  # next tokens  (B, T)
    return x.to(device), y.to(device)


# ---------------- model ----------------
# start from the tiny reference's random weights (HF's small init), loaded into MY model
hf = AutoModelForCausalLM.from_pretrained("tiny_qwen3")
cfg = MyQwen3Config.from_hf(hf.config)
model = load_qwen3(Qwen3(cfg), hf).to(device)
del hf
print("params:", sum(p.numel() for p in model.parameters()))

opt = torch.optim.AdamW(model.parameters(), lr=LR)


@torch.no_grad()
def generate(prompt, n=20):
    model.eval()
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    for _ in range(n):
        logits = model(ids[:, -cfg.sequence_length:])  # keep within the max positions
        nxt = logits[0, -1].argmax()
        ids = torch.cat([ids, nxt.view(1, 1)], dim=1)
    model.train()
    return tok.decode(ids[0])


print("\nBEFORE training:\n ", generate(PROMPT))

# ---------------- training loop ----------------
model.train()
t0 = time.time()
for step in range(1, STEPS + 1):
    x, y = get_batch()
    logits = model(x)                                                       # 1. forward (B, T, vocab)
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))    # 2. loss on next tokens
    opt.zero_grad()                                                         # 3. clear old gradients
    loss.backward()                                                         # 4. backward
    opt.step()                                                              # 5. update weights
    if step == 1 or step % 25 == 0:
        print(f"step {step:3d} | loss {loss.item():.3f} | {time.time() - t0:.0f}s")

print("\nAFTER training:\n ", generate(PROMPT))