from dataclasses import dataclass, field

@dataclass
class MyGptOssConfig:
    vocab_size : int = 151936 # tokenizer size: one embedding row per token
    sequence_length: int = 40960  # max positions RoPE is set up for
    n_layers: int = 28 # Blocks
    n_heads: int = 16 # Query Heads
    n_kv_heads: int = 8 # key/value heads (GQA: fewer than query heads)
    head_dim: int = 128 # width of ONE head
    h: int = 1024 # hidden size: width of every token vector
    ffn_hidden: int = 3072 # SwiGLU inner width (not 4*h anymore)
    rms_eps: float = 1e-6           # RMSNorm epsilon
    rope_theta: float = 1_000_000.0 # RoPE base: sets the rotation speeds
    tie_embeddings: bool = True     # output head reuses the token embedding
    rope_scaling: dict = None
    
    # MOE
    n_experts: int = 0              # experts per MoE layer (0 = dense model, like Level 1)
    top_k: int = 0                  # experts each token uses
    moe_ffn_hidden: int = 0         # SwiGLU width of ONE expert
    norm_topk: bool = False         # rescale the top-k weights to sum to 1
    
    # GPT OSS
    sliding_window: int = 128
    attn_bias: bool = True           # biases on q/k/v/o
    qk_norm: bool = False            # gpt-oss has no QK-norm
    layer_types: list = field(default_factory=list)   # "sliding_attention" / "full_attention" per layer
    swiglu_limit: float = 7.0
    swiglu_alpha: float = 1.702      # inside the sigmoid
    
    
    
    # Runs automatically after the dataclass is created.
    def __post_init__(self):
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be a multiple of n_kv_heads"
    
    # Q heads per KV head. Computed, not stored, so it can never go out of sync.
    @property
    def group_size(self):
        return self.n_heads // self.n_kv_heads

    # Instead of typing the numbers yourself, you hand it Hugging Face's config, and it copies every number across, translating HF's names into your names.
    @classmethod
    def from_hf(cls, hf):
        """Read every number from a Hugging Face config, so both models can't disagree."""
        rope = getattr(hf, "rope_parameters", None)              # newer transformers
        theta = rope["rope_theta"] if rope else hf.rope_theta    # older transformers
        return cls(
            vocab_size=hf.vocab_size,
            sequence_length=hf.max_position_embeddings,
            n_layers=hf.num_hidden_layers,
            n_heads=hf.num_attention_heads,
            n_kv_heads=hf.num_key_value_heads,
            head_dim=hf.head_dim,
            h=hf.hidden_size,
            ffn_hidden=hf.intermediate_size,
            rms_eps=hf.rms_norm_eps,
            rope_theta=rope["rope_theta"],
            rope_scaling=rope,
            tie_embeddings=hf.tie_word_embeddings,
            n_experts=hf.num_local_experts,              # gpt-oss name (Qwen3 says num_experts)
            top_k=hf.num_experts_per_tok,
            moe_ffn_hidden=hf.intermediate_size,         # gpt-oss: intermediate_size IS the expert width
            attn_bias=hf.attention_bias,
            qk_norm=False,
            layer_types=list(hf.layer_types),
            sliding_window=hf.sliding_window,
            swiglu_limit=hf.swiglu_limit,
            swiglu_alpha=hf.swiglu_alpha,
        )
    
    
    