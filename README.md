# attention-is-all-you-need

The Transformer from [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017), implemented from the equations in PyTorch, then trained until it actually learns algorithms.

`transformer.py` writes out every part of the paper. Only `Linear`, `Embedding`, `LayerNorm` and `Dropout` come from `torch.nn`.

| Paper | Here |
|---|---|
| 3.2.1 scaled dot-product attention, `softmax(QKᵀ/√d_k)V` | `scaled_dot_product_attention` |
| 3.2.2 multi-head attention | `MultiHeadAttention` (split, attend, concatenate, project) |
| 3.2.3 decoder masking | `subsequent_mask`, combined with the padding mask |
| 3.3 position-wise FFN, `max(0, xW₁+b₁)W₂+b₂` | `FeedForward` |
| 3.4 shared embeddings × √d_model, tied output projection | `Transformer.embed`, `decode` |
| 3.5 sinusoidal positional encoding | `positional_encoding` |
| 5.3 Adam (β₂ = 0.98, ε = 1e-9) with warm-up then 1/√step decay | `noam_rate` |
| 5.4 residual dropout, post-norm `LayerNorm(x + Sublayer(x))`, label smoothing 0.1 | `EncoderLayer`, `DecoderLayer`, `label_smoothed_loss` |

## Results

A small configuration (2 layers, d_model 128, 4 heads, d_ff 512, 927k parameters) trained on CPU for 3,000 steps of 128 examples. The score is exact match: the whole output sequence must be right, measured on 2,000 examples drawn after training.

| Task | Example | Exact match | Train time |
|---|---|---|---|
| reverse | `3 9 1 4` → `4 1 9 3` | **99.8%** | 152 s |
| sort | `3 9 1 4` → `1 3 4 9` | **97.1%** | 153 s |
| add | `4 7 2 + 9 5` → `5 6 7` | **95.0%** | 132 s |

Digits are opaque tokens, so the model has to learn to reverse, sort and carry; it is never shown arithmetic. Decoding is greedy (the paper used beam search of width 4).

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install torch pytest
.venv/bin/python -m pytest -q          # causality, padding, positional formula, LR schedule, tied weights
.venv/bin/python train.py              # all three tasks (~7 min on a laptop CPU)
.venv/bin/python train.py --task add --steps 6000
```

The tests check the properties the design relies on:
- Changing a later target token never changes earlier logits.
- Extra source padding changes nothing.
- The positional table matches the formula.
- The learning rate peaks at `warmup`.
