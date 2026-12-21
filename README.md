# Model Architecture Series

Rebuilding LLM architectures from scratch in PyTorch, one box of the diagram at a time,
and proving each piece matches Hugging Face's reference implementation.

| Level | Model | New pieces | Full-model match (float32) |
|---|---|---|---|
| 0 | GPT-2 | embeddings, MLP, attention, block, Conv1D weight layout | 8.4e-5 (1.7e-13 in float64) |
| 1 | Qwen3 | RMSNorm, SwiGLU, GQA, QK-norm, RoPE | 2.7e-7 |
| 2 | Qwen3-MoE | router, top-k, experts, 3-D expert weights | 2.4e-7 |
| 3 | GPT-OSS | attention sinks, sliding window, clamped SwiGLU, YaRN | 3.0e-7 |

## Method
1. Read the paper, diagram and Hugging Face modeling code.
2. Build one component at a time.
3. Load Hugging Face's weights into it and compare outputs (`tests/`).
4. Map each component to Megatron Core.

Later levels use tiny random configs (2 layers, width 64) built from the real model's config,
so everything runs on a laptop. Run `python reference.py` in a level folder to create its tiny model,
then `python -m tests.test_model`.