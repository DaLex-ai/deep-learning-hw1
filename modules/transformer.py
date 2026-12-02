"""Trainable Transformer encoder for the scratch NLP classifier."""

import torch
from torch import nn
from torch.nn import functional as F

from modules.embeddings import TokenEmbeddingPipeline


class MultiHeadSelfAttention(nn.Module):
    """Project queries, keys and values and mix valid tokens across positions."""

    def __init__(self, d_model: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if num_heads < 1 or d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by a positive num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.output = nn.Linear(d_model, d_model)

    def forward(self, hidden: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = hidden.shape
        qkv = self.qkv(hidden).reshape(
            batch_size, seq_len, 3, self.num_heads, self.head_dim
        )
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=key_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        combined = attended.transpose(1, 2).reshape(batch_size, seq_len, d_model)
        return self.output(combined)


class TransformerEncoderBlock(nn.Module):
    """A pre-norm self-attention block with a feed-forward residual branch."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.dropout(self.attention(self.attention_norm(hidden), key_mask))
        return hidden + self.dropout(self.ffn(self.ffn_norm(hidden)))


class TransformerEncoder(nn.Module):
    """Embed token IDs, then apply a stack of encoder blocks."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        max_len: int,
        dropout: float,
        pad_idx: int,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = TokenEmbeddingPipeline(vocab_size, d_model, max_len, dropout, pad_idx)
        self.layers = nn.ModuleList(
            TransformerEncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = input_ids != self.pad_idx
        key_mask = attention_mask[:, None, None, :].to(dtype=torch.bool)
        hidden = self.embedding(input_ids)
        for layer in self.layers:
            hidden = layer(hidden, key_mask)
        return self.norm(hidden)
