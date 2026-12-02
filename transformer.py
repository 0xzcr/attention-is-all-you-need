"""
The Transformer from "Attention Is All You Need" (Vaswani et al., 2017), written out
piece by piece in PyTorch. Section numbers in the comments point at the paper.

Only torch.nn building blocks are used (Linear, Embedding, LayerNorm, Dropout);
attention, multi-head attention, positional encoding, the encoder and decoder stacks,
masking, label smoothing and the learning-rate schedule are all written here.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# 3.2.1  Scaled dot-product attention
# ----------------------------------------------------------------------------

def scaled_dot_product_attention(query, key, value, mask=None):
    """
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

    query: [batch, heads, query_len, d_k]
    key, value: [batch, heads, key_len, d_k]
    mask: broadcastable to [batch, heads, query_len, key_len]; True = may attend

    Dividing by sqrt(d_k) keeps the dot products from growing with d_k, which would
    push the softmax into regions with tiny gradients.
    """
    d_k = query.size(-1)
    scores = query @ key.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ value, weights


# ----------------------------------------------------------------------------
# 3.2.2  Multi-head attention
# ----------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O,  head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)

    The h projections of size d_k = d_model / h are done as one d_model x d_model matrix
    each for Q, K and V, then split into heads, which is the same computation.
    """

    def __init__(self, d_model, heads, dropout):
        super().__init__()
        assert d_model % heads == 0, "d_model must divide evenly into heads"
        self.heads = heads
        self.d_k = d_model // heads
        self.project_query = nn.Linear(d_model, d_model)
        self.project_key = nn.Linear(d_model, d_model)
        self.project_value = nn.Linear(d_model, d_model)
        self.project_output = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.last_weights = None  # kept for inspecting attention maps

    def split_heads(self, x):
        """[batch, length, d_model] -> [batch, heads, length, d_k]"""
        batch, length, _ = x.shape
        return x.view(batch, length, self.heads, self.d_k).transpose(1, 2)

    def merge_heads(self, x):
        """[batch, heads, length, d_k] -> [batch, length, d_model]"""
        batch, _, length, _ = x.shape
        return x.transpose(1, 2).reshape(batch, length, self.heads * self.d_k)

    def forward(self, query, key, value, mask=None):
        query = self.split_heads(self.project_query(query))
        key = self.split_heads(self.project_key(key))
        value = self.split_heads(self.project_value(value))
        attended, weights = scaled_dot_product_attention(query, key, value, mask)
        self.last_weights = weights.detach()
        return self.dropout(self.project_output(self.merge_heads(attended)))


# ----------------------------------------------------------------------------
# 3.3  Position-wise feed-forward network
# ----------------------------------------------------------------------------

class FeedForward(nn.Module):
    """FFN(x) = max(0, x W_1 + b_1) W_2 + b_2, applied to each position separately."""

    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.expand = nn.Linear(d_model, d_ff)
        self.contract = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.contract(F.relu(self.expand(x))))


# ----------------------------------------------------------------------------
# 3.5  Sinusoidal positional encoding
# ----------------------------------------------------------------------------

def positional_encoding(max_len, d_model):
    """
    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    Each dimension is a sinusoid of a different wavelength, so PE(pos + k) is a linear
    function of PE(pos) and the model can attend by relative position.
    """
    positions = torch.arange(max_len).unsqueeze(1)                        # [max_len, 1]
    even_dims = torch.arange(0, d_model, 2)                                # 2i
    frequencies = torch.exp(-math.log(10000.0) * even_dims / d_model)     # 1 / 10000^(2i/d)
    table = torch.zeros(max_len, d_model)
    table[:, 0::2] = torch.sin(positions * frequencies)
    table[:, 1::2] = torch.cos(positions * frequencies)
    return table


# ----------------------------------------------------------------------------
# 3.1  Encoder and decoder layers
#
# Every sub-layer is wrapped as LayerNorm(x + Dropout(Sublayer(x))), the "post-norm"
# arrangement the paper uses (5.4: dropout on each sub-layer output before the residual).
# ----------------------------------------------------------------------------

class EncoderLayer(nn.Module):
    """Self-attention over the source, then the feed-forward network."""

    def __init__(self, d_model, heads, d_ff, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm_attention = nn.LayerNorm(d_model)
        self.norm_feed_forward = nn.LayerNorm(d_model)

    def forward(self, x, source_mask):
        x = self.norm_attention(x + self.self_attention(x, x, x, source_mask))
        return self.norm_feed_forward(x + self.feed_forward(x))


class DecoderLayer(nn.Module):
    """Masked self-attention, then attention over the encoder output, then feed-forward."""

    def __init__(self, d_model, heads, d_ff, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, heads, dropout)
        self.cross_attention = MultiHeadAttention(d_model, heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm_self = nn.LayerNorm(d_model)
        self.norm_cross = nn.LayerNorm(d_model)
        self.norm_feed_forward = nn.LayerNorm(d_model)

    def forward(self, x, memory, source_mask, target_mask):
        x = self.norm_self(x + self.self_attention(x, x, x, target_mask))
        x = self.norm_cross(x + self.cross_attention(x, memory, memory, source_mask))
        return self.norm_feed_forward(x + self.feed_forward(x))


# ----------------------------------------------------------------------------
# Masks
# ----------------------------------------------------------------------------

def padding_mask(tokens, pad_id):
    """[batch, len] -> [batch, 1, 1, len]: True where the key is a real token."""
    return (tokens != pad_id)[:, None, None, :]


def subsequent_mask(length):
    """[1, 1, len, len] lower-triangular: position i may attend to positions <= i (3.2.3)."""
    return torch.tril(torch.ones(length, length, dtype=torch.bool))[None, None]


# ----------------------------------------------------------------------------
# The full encoder-decoder model
# ----------------------------------------------------------------------------

class Transformer(nn.Module):
    """
    Paper base model: layers=6, d_model=512, heads=8, d_ff=2048, dropout=0.1.

    Source and target share one vocabulary, so (3.4) one embedding matrix serves the
    encoder input, the decoder input and the pre-softmax projection, and embeddings are
    multiplied by sqrt(d_model).
    """

    def __init__(self, vocab_size, pad_id, layers=6, d_model=512, heads=8, d_ff=2048, dropout=0.1, max_len=512):
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.register_buffer("position_table", positional_encoding(max_len, d_model), persistent=False)
        self.embedding_dropout = nn.Dropout(dropout)
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, heads, d_ff, dropout) for _ in range(layers)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(d_model, heads, d_ff, dropout) for _ in range(layers)])
        self.reset_parameters()

    def reset_parameters(self):
        """Xavier-uniform for every matrix, as in common reference implementations."""
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def embed(self, tokens):
        scaled = self.embedding(tokens) * math.sqrt(self.d_model)
        return self.embedding_dropout(scaled + self.position_table[: tokens.size(1)])

    def encode(self, source):
        source_mask = padding_mask(source, self.pad_id)
        x = self.embed(source)
        for layer in self.encoder_layers:
            x = layer(x, source_mask)
        return x, source_mask

    def decode(self, target, memory, source_mask):
        """Logits for the next token at every target position."""
        target_mask = padding_mask(target, self.pad_id) & subsequent_mask(target.size(1)).to(target.device)
        x = self.embed(target)
        for layer in self.decoder_layers:
            x = layer(x, memory, source_mask, target_mask)
        return x @ self.embedding.weight.T  # tied output projection

    def forward(self, source, target):
        memory, source_mask = self.encode(source)
        return self.decode(target, memory, source_mask)

    @torch.no_grad()
    def greedy_decode(self, source, bos_id, eos_id, max_len):
        """
        Generate one token at a time, always taking the most likely one.
        (The paper uses beam search of width 4; greedy is enough for the tasks here.)
        """
        memory, source_mask = self.encode(source)
        output = torch.full((source.size(0), 1), bos_id, dtype=torch.long, device=source.device)
        finished = torch.zeros(source.size(0), dtype=torch.bool, device=source.device)
        for _ in range(max_len):
            next_token = self.decode(output, memory, source_mask)[:, -1].argmax(dim=-1)
            next_token = next_token.masked_fill(finished, self.pad_id)  # keep finished rows padded
            output = torch.cat([output, next_token[:, None]], dim=1)
            finished = finished | (next_token == eos_id)
            if finished.all():
                break
        return output[:, 1:]


# ----------------------------------------------------------------------------
# 5.3  Optimizer schedule and 5.4  label smoothing
# ----------------------------------------------------------------------------

def noam_rate(step, d_model, warmup):
    """lrate = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5): linear warm-up, then 1/sqrt(step) decay."""
    step = max(step, 1)
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


def label_smoothed_loss(logits, targets, pad_id, smoothing=0.1):
    """
    Cross-entropy against a smoothed target: 1 - smoothing on the right token and the
    rest spread over the others. It hurts perplexity but helps accuracy (paper: eps_ls = 0.1).
    Padding positions are ignored.
    """
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=pad_id,
        label_smoothing=smoothing,
    )
