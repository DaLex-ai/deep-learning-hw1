"""Reproducible comparison of tokenization strategies on Russian MASSIVE.

Run: python -m scripts.analyze_tokenization
Fits vocabulary and BPE on train only; evaluates on a fixed validation subset.
"""
import json
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

from modules.tokenization import (
    BPETokenizer, Vocabulary, character_tokenize, word_tokenize, tokenizer_statistics,
)


def main():
    dataset = load_dataset("mteb/amazon_massive_scenario", "ru")
    train = dataset["train"].shuffle(seed=42).select(range(512))["text"]
    val = dataset["validation"].shuffle(seed=42).select(range(256))["text"]
    bpe = BPETokenizer(vocab_size=512).fit(train)
    hf = AutoTokenizer.from_pretrained("cointegrated/rubert-tiny2")
    tokenizers = {
        "character": (character_tokenize, Vocabulary(t for x in train for t in character_tokenize(x))),
        "word": (word_tokenize, Vocabulary(t for x in train for t in word_tokenize(x))),
        "bpe": (bpe.tokenize, bpe.vocab),
    }
    results = {}
    for name, (tokenize, vocab) in tokenizers.items():
        stats = tokenizer_statistics(val, tokenize)
        ids = [idx for text in val for idx in vocab.encode(tokenize(text))]
        stats["unk_rate"] = sum(idx == vocab.unk_id for idx in ids) / max(1, len(ids))
        stats["vocab_size"] = len(vocab)
        results[name] = stats
    stats = tokenizer_statistics(val, hf.tokenize)
    ids = [idx for text in val for idx in hf.encode(text, add_special_tokens=False)]
    stats["unk_rate"] = sum(idx == hf.unk_token_id for idx in ids) / max(1, len(ids))
    stats["vocab_size"] = len(hf)
    results["rubert_wordpiece"] = stats
    examples = [
        {"text": text, "character": character_tokenize(text), "word": word_tokenize(text),
         "bpe": bpe.tokenize(text), "rubert_wordpiece": hf.tokenize(text)}
        for text in val[:3]
    ]
    report = {
        "dataset": "mteb/amazon_massive_scenario/ru", "seed": 42,
        "train_subset": len(train), "validation_subset": len(val),
        "results": results, "examples": examples,
        "note": "The pretrained WordPiece tokenizer used in 4N has a different training corpus and vocabulary size."
    }
    path = Path("results") / "nlp" / "tokenization_analysis.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
