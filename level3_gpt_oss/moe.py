# The full flow:

# Get the token's hidden state: 64 numbers.
# Router scores it: router(x) is a Linear (64 → 4), giving 4 scores, one per expert.
# Softmax on those 4 scores turns them into probabilities that sum to 1.
# Pick the top 2: their ids (idx) and their probabilities (weights).
# Rescale the 2 weights so they sum to 1.

# And then:

# Send the token to those 2 experts. Each one runs its SwiGLU on the token's hidden state and returns 64 numbers.
# Weight each expert's output: w1 × expertA(x) and w2 × expertB(x).
# Add them up: out = w1 × expertA(x) + w2 × expertB(x), also 64 numbers.
# Back in the block, the residual adds it: x = x + out. The token leaves the layer, goes to the next block, where a new router may choose different experts.


import torch
import torch.nn as nn
import torch.nn.functional as F

from mlp import SwiGLU

class ClampedSwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.limit = cfg.swiglu_limit    # 7.0
        self.alpha = cfg.swiglu_alpha    # 1.702
        self.gate = nn.Linear(cfg.h, cfg.moe_ffn_hidden, bias=True)
        self.up = nn.Linear(cfg.h, cfg.moe_ffn_hidden, bias=True)
        self.down = nn.Linear(cfg.moe_ffn_hidden, cfg.h, bias=True)
    
    def forward(self,x):
        gate = self.gate(x).clamp(max=self.limit)
        up = self.up(x).clamp(min=-self.limit, max=self.limit)
        glu = gate * torch.sigmoid(self.alpha * gate)
        return self.down((up + 1) * glu)      
    

class MoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.top_k = cfg.top_k 
        # self.norm_topk = cfg.norm_topk
        self.router = nn.Linear(cfg.h, cfg.n_experts, bias=True)
        self.experts  = nn.ModuleList(
            [ClampedSwiGLU(cfg) for _ in range(cfg.n_experts)] 
        )
    
    def forward(self,x):
        B, T, h = x.shape
        
        # Step 0: Flatten
        # Routing is decided per token, so batch and position don't matter here. 
        # # We just have a list of 3 tokens, each a 64-number vector.
        x = x.view(-1, h)    # Flatten  
        
        # # Step 1: The router scores every expert
        # probs = F.softmax(self.router(x), dim=-1)    # (3, 4)
        
        # # Step 2: Keep the top K
        # weights, idx = probs.topk(self.top_k, dim=-1)
        
        # # Step 3: Rescale so the two weights sum to 1
        # if self.norm_topk:
        #     weights = weights / weights.sum(dim=-1, keepdim=True)
            
        
        # router: top-k on the RAW scores first, then softmax over just those k
        scores = self.router(x)                                       # (N, n_experts)
        top_scores, idx = scores.topk(self.top_k, dim=-1)             # (N, top_k)
        weights = F.softmax(top_scores, dim=-1)                       # (N, top_k), already sums to 1

        
        # Step 4: Each expert processes its tokens
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            tok, slot = torch.where(idx == e)             # which tokens picked expert e, and in which slot
            if len(tok) == 0:
                continue                                  # nobody chose this expert
        
        
            # Step 5: Weighted sum back into each token
            a = x[tok]                     # 1. pick out the tokens that chose expert 0
            b = expert(a)                  # 2. run expert 0 on just those tokens
            w = weights[tok, slot, None]   # 3. each token's weight for expert 0
            out[tok] += w * b              # 4. add the weighted result into those tokens' outputs
        return out.view(B, T, h)