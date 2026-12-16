"""Token embeddings, sinusoidal positions and dynamic batch padding."""
import math

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


def collate_fn(
    sequences: list[list[int]], pad_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad to the longest sequence and return a boolean mask of real tokens."""
    if not sequences:
        raise ValueError("sequences must not be empty")
    tokens = [torch.as_tensor(sequence, dtype=torch.long) for sequence in sequences]
    input_ids = pad_sequence(tokens, batch_first=True, padding_value=pad_id)
    lengths = torch.tensor([len(sequence) for sequence in sequences])
    attention_mask = torch.arange(input_ids.size(1)) < lengths.unsqueeze(1)
    return input_ids, attention_mask


def sinusoidal_position_encoding(max_len: int, d_model: int) -> torch.Tensor:
    """Return a (max_len, d_model) sinusoidal position matrix."""
    if max_len < 1 or d_model < 1:
        raise ValueError("max_len and d_model must be positive")
    positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    inverse_frequency = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-math.log(10000.0) / d_model)
    )
    angles = positions * inverse_frequency
    encoding = torch.empty(max_len, d_model)
    encoding[:, 0::2] = angles.sin()
    encoding[:, 1::2] = angles[:, : d_model // 2].cos()
    return encoding


class TokenEmbeddingPipeline(nn.Module):
    """Scale token embeddings, add sinusoidal positions, normalize and drop out."""

    def __init__(
        self, vocab_size: int, d_model: int, max_len: int, dropout: float, pad_idx: int
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.scale = math.sqrt(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("positions", sinusoidal_position_encoding(max_len, d_model))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (B, L)")
        seq_len = input_ids.size(1)
        if seq_len > self.positions.size(0):
            raise ValueError(f"Sequence length {seq_len} exceeds max_len {self.positions.size(0)}")
        tokens = self.token_embedding(input_ids) * self.scale
        positions = self.positions[:seq_len].to(dtype=tokens.dtype)
        return self.dropout(self.norm(tokens + positions))
