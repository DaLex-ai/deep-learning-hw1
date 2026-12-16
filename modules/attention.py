"""Scaled dot-product attention implemented with elementary tensor operations."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    training: bool = True,
    return_weights: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute softmax(QK^T / sqrt(d_k))V; True mask entries are visible.

    Leading batch/head axes broadcast. Mask must be broadcastable to
    (..., query_length, key_length). Fully masked rows produce zeros.
    """
    if query.ndim < 2 or key.ndim != query.ndim or value.ndim != query.ndim:
        raise ValueError("Q, K and V must have matching ranks >= 2")
    if query.shape[-1] != key.shape[-1] or key.shape[-2] != value.shape[-2]:
        raise ValueError("incompatible Q, K, V dimensions")
    if not 0 <= dropout_p < 1:
        raise ValueError("dropout_p must be in [0, 1)")
    scores = (query @ key.transpose(-2, -1)) / math.sqrt(query.size(-1))
    if mask is not None:
        if mask.dtype != torch.bool:
            raise ValueError("attention mask must be boolean")
        mask = torch.broadcast_to(mask, scores.shape)
        scores = scores.masked_fill(~mask, float("-inf"))
        # Avoid softmax(-inf, ..., -inf), which is undefined.
        scores = torch.where(mask.any(dim=-1, keepdim=True), scores, 0.0)
    weights = scores.softmax(dim=-1)
    if mask is not None:
        weights = weights.masked_fill(~mask, 0.0)
    output = F.dropout(weights, p=dropout_p, training=training) @ value
    return (output, weights) if return_weights else output


class MultiHeadSelfAttention(nn.Module):
    """Independent projected attention heads followed by an output projection."""

    def __init__(self, d_model: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if num_heads < 1 or d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by a positive num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.output = nn.Linear(d_model, d_model)

    def forward(self, hidden: torch.Tensor, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch_size, seq_len, d_model = hidden.shape
        qkv = self.qkv(hidden).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if key_mask is not None and key_mask.ndim == 2:
            key_mask = key_mask[:, None, None, :]
        attended = scaled_dot_product_attention(
            query, key, value, mask=key_mask,
            dropout_p=self.dropout, training=self.training,
        )
        combined = attended.transpose(1, 2).reshape(batch_size, seq_len, d_model)
        return self.output(combined)
