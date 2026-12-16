"""Deterministic educational word, character and BPE tokenization."""
from collections import Counter
import re
from collections.abc import Iterable

PAD = "[PAD]"
UNK = "[UNK]"
BOS = "[BOS]"
EOS = "[EOS]"
SPECIAL_TOKENS = (PAD, UNK, BOS, EOS)


def word_tokenize(text: str) -> list[str]:
    """Keep punctuation as separate units; Unicode words are supported."""
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


def character_tokenize(text: str) -> list[str]:
    """Character-level tokenization including whitespace."""
    return list(text)


class Vocabulary:
    """Frequency-ordered vocabulary with stable special token IDs."""

    def __init__(self, tokens: Iterable[str] = (), min_freq: int = 1) -> None:
        if min_freq < 1:
            raise ValueError("min_freq must be positive")
        counts = Counter(tokens)
        ordered = sorted(
            (token for token, count in counts.items()
             if count >= min_freq and token not in SPECIAL_TOKENS),
            key=lambda token: (-counts[token], token),
        )
        self.id_to_token = list(SPECIAL_TOKENS) + ordered
        self.token_to_id = {token: idx for idx, token in enumerate(self.id_to_token)}

    def __len__(self) -> int:
        return len(self.id_to_token)

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK]

    def encode(self, tokens: Iterable[str]) -> list[int]:
        return [self.token_to_id.get(token, self.unk_id) for token in tokens]

    def decode(self, ids: Iterable[int]) -> list[str]:
        return [
            self.id_to_token[idx] if 0 <= idx < len(self) else UNK
            for idx in ids
        ]


def _merge(sequence: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    """Replace non-overlapping adjacent instances of pair."""
    result = []
    i = 0
    while i < len(sequence):
        if i + 1 < len(sequence) and sequence[i:i + 2] == pair:
            result.append(pair[0] + pair[1])
            i += 2
        else:
            result.append(sequence[i])
            i += 1
    return tuple(result)


class BPETokenizer:
    """Train greedy frequent-pair merges on text; preserve spaces as units."""

    def __init__(self, vocab_size: int = 256, min_pair_freq: int = 2) -> None:
        if vocab_size <= len(SPECIAL_TOKENS) or min_pair_freq < 1:
            raise ValueError("invalid vocabulary size or minimum pair frequency")
        self.vocab_size = vocab_size
        self.min_pair_freq = min_pair_freq
        self.merges: list[tuple[str, str]] = []
        self.vocab: Vocabulary | None = None

    @staticmethod
    def _segments(text: str) -> list[str]:
        return re.findall(r"\s+|\S+", text)

    def fit(self, texts: Iterable[str]) -> "BPETokenizer":
        words = Counter(
            tuple(segment)
            for text in texts for segment in self._segments(text)
        )
        symbols = {char for word in words for char in word}
        if len(symbols) + len(SPECIAL_TOKENS) > self.vocab_size:
            raise ValueError("vocab_size is smaller than the character alphabet")
        self.merges = []
        while len(symbols) + len(SPECIAL_TOKENS) < self.vocab_size:
            pairs: Counter[tuple[str, str]] = Counter()
            for word, frequency in words.items():
                for pair in zip(word, word[1:]):
                    pairs[pair] += frequency
            if not pairs:
                break
            pair = min(pairs, key=lambda p: (-pairs[p], p))
            if pairs[pair] < self.min_pair_freq:
                break
            self.merges.append(pair)
            symbols.add("".join(pair))
            merged_words: Counter[tuple[str, ...]] = Counter()
            for word, frequency in words.items():
                merged_words[_merge(word, pair)] += frequency
            words = merged_words
        self.vocab = Vocabulary(sorted(symbols))
        return self

    def tokenize(self, text: str) -> list[str]:
        if self.vocab is None:
            raise RuntimeError("fit the tokenizer first")
        output: list[str] = []
        for segment in self._segments(text):
            units = tuple(segment)
            for pair in self.merges:
                units = _merge(units, pair)
            output.extend(units)
        return output

    def encode(self, text: str) -> list[int]:
        units = self.tokenize(text)
        assert self.vocab is not None
        return self.vocab.encode(units)

    def decode(self, ids: Iterable[int]) -> str:
        if self.vocab is None:
            raise RuntimeError("fit the tokenizer first")
        return "".join(self.vocab.decode(ids))


def tokenizer_statistics(texts: Iterable[str], tokenize) -> dict[str, float | int]:
    """Report length and type statistics on a fixed corpus."""
    sequences = [tokenize(text) for text in texts]
    lengths = [len(sequence) for sequence in sequences]
    return {
        "texts": len(lengths),
        "tokens": sum(lengths),
        "unique_tokens": len({token for sequence in sequences for token in sequence}),
        "mean_length": sum(lengths) / len(lengths) if lengths else 0.0,
        "max_length": max(lengths, default=0),
    }
