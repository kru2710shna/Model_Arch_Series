import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
import math

@dataclass
class GPT2Config:
    vocab_size: int = 50257  # It is the total number of unique tokens GPT-2's tokenizer knows.
    sequence_length: int = 1024  # Sequence Length
    n_layers: int = 12  # The Brown Block - We keep 12 instead of 48 for ease
    n_heads: int = 12 # Heads Matching the layers 
    h: int = 768 # Hidden State or Width of every token
    dropout: float = 0.0



class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc_a = nn.Linear(cfg.h, 4* cfg.h) # nn.Linear(in , out)
        self.fc_b = nn.Linear(cfg.h*4, cfg.h) # nn.Linear(in , out)
        
    def forward(self,x):
        x = self.fc_a(x) # FROM (h) TO (4h)
        # x = F.gelu(x) # APPLY NON-Linear Function to learn 
        x = F.gelu(x, approximate="tanh") # APPLY NON-Linear Function to learn  - AFTER DEBUG
        x = self.fc_b(x) # FROM (4h) TO (h)
        return x 
        

class GPT2(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size , cfg.h) # Token embedding (50257, 768): there are 50,257 possible tokens, with each hidden cols (768)
        self.position_embedding = nn.Embedding(cfg.sequence_length , cfg.h) # Position embedding (1024, 768): there are 1,024 possible positions (0 to 1023), so 1,024 rows with each hidden cols (768)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.h)
        self.head = nn.Linear(cfg.h, cfg.vocab_size, bias=False)
        self.head.weight = self.token_embedding.weight
        
    def forward(self,ids):
        B , T  = ids.shape # B = batch , T = Token and shape of Tensor is (B, T, h)
        pos = torch.arange(T, device=ids.device) # shape (5,)
        x = self.token_embedding(ids) + self.position_embedding(pos) # self.token_embed(ids)  = (B, T, 768) = (T, 768) = (B, T, 768) # broadcasting
        for block in self.blocks:
            x = block(x)                                               # (B, T, 768), 12 times
        x = self.ln_f(x)                                               # (B, T, 768)
        return self.head(x)     
        
              
class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads # 12 
        self.head_dim = cfg.h // cfg.n_heads # 768 // 12  =  64
        self.qkv = nn.Linear(cfg.h, 3 * cfg.h)
        self.proj = nn.Linear(cfg.h, cfg.h)  
    
    def forward(self,x):
        B , T , C  = x.shape # Batch, Token, hidden dimention (1, 5, 768)
        q , k , v = self.qkv(x).split(C, dim=2) # step 1: 3 × (B, T, 768)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2) 
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2) 
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2) 
        
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        scores = scores.masked_fill(~mask, float("-inf")) 
        
        weights = F.softmax(scores, dim=-1)     
        out = weights @ v 
        out = out.transpose(1, 2).contiguous().view(B, T, C) 
        return self.proj(out)  
        
        
class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.h)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.h)
        self.mlp = MLP(cfg)
    
    def forward(self,x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x 
    