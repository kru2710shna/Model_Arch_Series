import time
import torch
import torch.nn.functional as F
from transformers import GPT2Tokenizer

from my_gpt2 import GPT2, GPT2Config
from load_hf import load_gpt2

# ---------------- settings ----------------
DATA_FILE = "data.txt"
B = 4            # sentences per batch
T = 64           # tokens per sentence
STEPS = 100      # training steps
LR = 1e-4        # learning rate (small: we're fine-tuning, not training from scratch)
PROMPT = "Tensor parallelism"
torch.manual_seed(0)

device = "mps" if torch.backends.mps.is_available() else "cpu"   # Apple GPU if available
print("device:", device)

# ---------------- data ----------------
tok = GPT2Tokenizer.from_pretrained("gpt2")
text = open(DATA_FILE).read()
data = torch.tensor(tok(text).input_ids)          # the whole file as one long row of token ids
print("tokens in file:", len(data))


def get_batch():
    starts = torch.randint(len(data) - T - 1, (B,))          # B random start positions
    x = torch.stack([data[s : s + T] for s in starts])        # input tokens   (B, T)
    y = torch.stack([data[s + 1 : s + T + 1] for s in starts])  # next tokens  (B, T), shifted by 1
    return x.to(device), y.to(device)


# ---------------- model ----------------
model = load_gpt2(GPT2(GPT2Config())).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=LR)


@torch.no_grad()
def generate(prompt, n=25):
    model.eval()
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    for _ in range(n):
        logits = model(ids[:, -1024:])                 # (1, t, 50257)
        nxt = logits[0, -1].argmax()                    # most likely next token
        ids = torch.cat([ids, nxt.view(1, 1)], dim=1)   # append and repeat
    model.train()
    return tok.decode(ids[0])


print("\nBEFORE training:\n ", generate(PROMPT))

# ---------------- training loop ----------------
model.train()
t0 = time.time()
for step in range(1, STEPS + 1):
    x, y = get_batch()
    logits = model(x)                                              # 1. forward   (B, T, 50257)
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)),      # 2. loss: how wrong were
                           y.view(-1))                             #    the next-token guesses?
    opt.zero_grad()                                                # 3. clear old gradients
    loss.backward()                                                # 4. backward: compute gradients
    opt.step()                                                     # 5. update weights
    if step % 10 == 0 or step == 1:
        print(f"step {step:3d} | loss {loss.item():.3f} | {time.time() - t0:.0f}s")

print("\nAFTER training:\n ", generate(PROMPT))