"""Local regression tests for the shared Transformer components and 4N."""
import math

import pytest
import torch
from torch.nn import functional as F

from modules.attention import MultiHeadSelfAttention, scaled_dot_product_attention
from modules.embeddings import TokenEmbeddingPipeline, collate_fn, sinusoidal_position_encoding
from modules.tokenization import BPETokenizer, Vocabulary, character_tokenize, word_tokenize
from modules.transformer import TransformerEncoder, TransformerEncoderBlock
from modules.text_classifier import TextClassifier, masked_mean_pooling


def test_tokenization_and_vocabulary():
    assert word_tokenize("Привет, мир!") == ["Привет", ",", "мир", "!"]
    assert character_tokenize("a b") == ["a", " ", "b"]
    vocab = Vocabulary(["a", "b", "a"], min_freq=2)
    assert vocab.pad_id == 0
    assert vocab.decode(vocab.encode(["a", "b"])) == ["a", "[UNK]"]


def test_bpe_roundtrip_and_determinism():
    texts = ["низ низ низко", "низко ниже", "низ ниже"]
    first = BPETokenizer(32).fit(texts)
    second = BPETokenizer(32).fit(reversed(texts))
    assert first.merges == second.merges
    assert first.decode(first.encode(texts[0])) == texts[0]
    assert len(first.tokenize("низ низ")) < len("низ низ")
    assert first.vocab.unk_id in first.encode("🦉")


def test_dynamic_padding():
    ids, mask = collate_fn([[1, 0, 3], [4], []], pad_id=0)
    assert ids.tolist() == [[1, 0, 3], [4, 0, 0], [0, 0, 0]]
    assert mask.dtype == torch.bool
    assert mask.tolist() == [[True, True, True], [True, False, False], [False] * 3]


@pytest.mark.parametrize("d", [4, 5])
def test_sinusoidal_encoding(d):
    pe = sinusoidal_position_encoding(3, d)
    assert pe.shape == (3, d)
    torch.testing.assert_close(pe[0, 0::2], torch.zeros_like(pe[0, 0::2]))
    torch.testing.assert_close(pe[0, 1::2], torch.ones_like(pe[0, 1::2]))
    assert pe[1, 0].item() == pytest.approx(math.sin(1.0))


def test_embedding_scale():
    torch.manual_seed(42)
    model = TokenEmbeddingPipeline(12, 8, 6, 0.0, 0).eval()
    ids = torch.tensor([[1, 3, 0], [5, 6, 2]])
    raw = model.token_embedding(ids)
    expected = model.norm(raw * math.sqrt(8) + model.positions[:3])
    torch.testing.assert_close(model(ids), expected)
    assert not torch.allclose(model(ids), model.norm(raw + model.positions[:3]))
    with pytest.raises(ValueError):
        model(torch.ones(1, 7, dtype=torch.long))


def test_attention_reference_and_gradient():
    torch.manual_seed(42)
    q, k, v = [torch.randn(2, 3, 4, 5, requires_grad=True) for _ in range(3)]
    mask = torch.tensor([[[[True, True, False, True]]], [[[False, False, False, False]]]])
    actual, weights = scaled_dot_product_attention(q, k, v, mask, return_weights=True)
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(actual, expected)
    assert torch.count_nonzero(weights[1]) == 0
    assert torch.count_nonzero(weights[0, :, :, 2]) == 0
    torch.testing.assert_close(weights[0].sum(-1), torch.ones(3, 4))
    actual.sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (q, k, v))


def test_attention_known_numbers():
    q = k = torch.tensor([[[1., 0.], [0., 1.]]])
    v = torch.tensor([[[2.], [6.]]])
    actual, weights = scaled_dot_product_attention(q, k, v, return_weights=True)
    p = math.exp(1/math.sqrt(2))/(math.exp(1/math.sqrt(2))+1)
    assert actual[0, 0, 0].item() == pytest.approx(2*p + 6*(1-p))
    torch.testing.assert_close(weights.sum(-1), torch.ones(1, 2))


def test_mha_and_block():
    x = torch.randn(2, 4, 8, requires_grad=True)
    mask = torch.ones(2, 1, 1, 4, dtype=torch.bool)
    mha = MultiHeadSelfAttention(8, 2, 0.0)
    assert mha(x, mask).shape == x.shape
    block = TransformerEncoderBlock(8, 2, 16, 0.0)
    out = block(x, mask)
    assert out.shape == x.shape
    out.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_encoder_padding_invariance():
    torch.manual_seed(42)
    model = TransformerEncoder(20, 8, 2, 16, 2, 8, 0.0, 0).eval()
    short = torch.tensor([[2, 3, 4]])
    padded = torch.tensor([[2, 3, 4, 0, 0]])
    torch.testing.assert_close(model(short), model(padded)[:, :3], atol=1e-6, rtol=1e-5)


def test_classifier_training_and_pooling():
    torch.manual_seed(42)
    ids, mask = collate_fn([[1, 2, 3], [3, 4]])
    model = TextClassifier(vocab_size=20, num_classes=3, d_model=8, num_heads=2,
                           d_ff=16, num_layers=2, max_len=8, dropout=0.)
    logits = model(ids, mask)
    assert logits.shape == (2, 3)
    loss = F.cross_entropy(logits, torch.tensor([0, 2]))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    hidden = torch.tensor([[[1.], [3.], [100.]], [[1.], [2.], [3.]]])
    masks = torch.tensor([[True, True, False], [False, False, False]])
    torch.testing.assert_close(masked_mean_pooling(hidden, masks), torch.tensor([[2.], [0.]]))
