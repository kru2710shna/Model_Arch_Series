#               GPT-2                                      Qwen3
#               ─────                                      ─────
# x             (B, T, 768)                                (B, T, 64)

# 1. PROJECT    one fused Linear                           three separate Linears
#               qkv = c_attn(x)  (B,T,2304)                q = q_proj(x)  (B,T,128)   ← 4 heads × 32
#               split → q,k,v    3 × (B,T,768)             k = k_proj(x)  (B,T,64)    ← 2 heads × 32
#                                                          v = v_proj(x)  (B,T,64)    ← 2 heads × 32

# 2. SPLIT      q,k,v → (B,T,12,64)                        q → (B,T,4,32)
#    HEADS      same head count for all three              k,v → (B,T,2,32)   ← fewer heads

# 3. QK-NORM    —                                          q = q_norm(q), k = k_norm(k)
#                                                          (RMSNorm over each head's 32 numbers)

# 4. HEADS      transpose → (B,12,T,64)                    q → (B,4,T,32),  k,v → (B,2,T,32)
#    FIRST

# 5. ROPE       —  (position was already ADDED             rotate q and k by position   ← next step
#                   at the bottom: wte + wpe)              (v is NOT rotated)

# 6. GQA        —                                          k,v: repeat_interleave ×2
#                                                          (B,2,T,32) → (B,4,T,32)

# 7. SCORES     q @ kᵀ / √64   (B,12,T,T)                  q @ kᵀ / √32   (B,4,T,T)

# 8. MASK       causal: future → -inf                      same

# 9. SOFTMAX    over last dim                              same

# 10. × V       weights @ v    (B,12,T,64)                 weights @ v    (B,4,T,32)

# 11. MERGE     → (B,T,768)                                → (B,T,128)   ← 4 × 32, NOT h

# 12. OUT PROJ  c_proj: 768 → 768                          o_proj: 128 → 64   ← back to h

# import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from rmsnorm import RMSNorm
from rope import apply_rope  


class Attention(nn.Module):
    def __init__(self, cfg,layer_idx):
        super().__init__()
        self.n_heads = cfg.n_heads # query heads
        self.n_kv_heads = cfg.n_kv_heads # k/v heads
        self.head_dim = cfg.head_dim # width of one head
        self.group_size = cfg.group_size # 2 Query heads share each KV head

        is_sliding = cfg.layer_types[layer_idx] == "sliding_attention"
        self.window = cfg.sliding_window if is_sliding else None
        
        self.q_proj = nn.Linear(cfg.h , cfg.n_heads * cfg.head_dim, bias=cfg.attn_bias) # q = q_proj(x)  (B,T,128)   ← 4 heads × 32
        self.k_proj = nn.Linear(cfg.h , cfg.n_kv_heads * cfg.head_dim, bias=cfg.attn_bias) # k = k_proj(x)  (B,T,64)    ← 2 heads × 32
        self.v_proj = nn.Linear(cfg.h , cfg.n_kv_heads * cfg.head_dim, bias=cfg.attn_bias) # v = v_proj(x)  (B,T,64)    ← 2 heads × 32
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.h, bias=cfg.attn_bias)  # o_proj: 128 → 64   ← back to h 
        
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_eps) if cfg.qk_norm else None
        
        self.sinks = nn.Parameter(torch.zeros(cfg.n_heads))
    
    def forward(self,x,cos,sin):
        B , T , _ = x.shape
        
        # 1. project, then split into heads: (B, T, heads, head_dim)
        q = self.q_proj(x).view(B,T, self.n_heads , self.head_dim)
        k = self.k_proj(x).view(B,T,self.n_kv_heads , self.head_dim)
        v = self.v_proj(x).view(B,T,self.n_kv_heads , self.head_dim)
        
        # 2. QK-norm on each head, then heads before tokens: (B, heads, T, head_dim)
        if self.q_norm is not None:                      # skipped for gpt-oss
            q, k = self.q_norm(q), self.k_norm(k)
        q = q.transpose(1, 2)       
        k = k.transpose(1, 2)        
        v = v.transpose(1, 2)
        
        
        # (RoPE goes here in the next step)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        
        # 3. GQA: copy each KV head for its group of query heads -> (B, n_heads, T, head_dim)
        k = k.repeat_interleave(self.group_size, dim=1)
        v = v.repeat_interleave(self.group_size, dim=1)
        
        # 4. same attention math as GPT-2
        scores = q @ k.transpose(-2,-1) / math.sqrt(self.head_dim)
        i = torch.arange(T, device=x.device).view(T, 1)
        j = torch.arange(T, device=x.device).view(1, T)
        allowed = j <= i
        if self.window is not None:
            allowed = allowed & (i - j < self.window)     # NEW: only the last `window` tokens
        scores = scores.masked_fill(~allowed, float("-inf"))
        
        sink = self.sinks.view(1, -1, 1, 1).expand(B, -1, T, 1)    # (B, H, T, 1)
        probs = F.softmax(torch.cat([scores, sink], dim=-1), dim=-1) # scores (B,H,T,T) → (B,H,T,T+1): one extra column
        probs = probs[..., :-1] # after softmax, drop that last column
        out = probs @ v

        
        # 5. merge heads and project back to h
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(out)