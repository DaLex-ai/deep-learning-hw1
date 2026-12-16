"""Pre-normalized Transformer encoder for the scratch NLP classifier."""
import torch
from torch import nn

from modules.attention import MultiHeadSelfAttention
from modules.embeddings import TokenEmbeddingPipeline


class TransformerEncoderBlock(nn.Module):
    """Pre-norm multi-head attention and FFN with residual connections."""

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
    """Embed IDs, apply encoder blocks and final layer normalization."""

    def __init__(
        self, vocab_size: int, d_model: int, num_heads: int, d_ff: int,
        num_layers: int, max_len: int, dropout: float, pad_idx: int,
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
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (B, L)")
        if attention_mask is None:
            attention_mask = input_ids != self.pad_idx
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids")
        key_mask = attention_mask[:, None, None, :].to(dtype=torch.bool)
        hidden = self.embedding(input_ids)
        for layer in self.layers:
            hidden = layer(hidden, key_mask)
        return self.norm(hidden)
