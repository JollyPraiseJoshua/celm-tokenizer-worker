#!/usr/bin/env python3
"""Offline integration smoke test for the pinned CELM tokenizer and TinyGPT."""
import hashlib
import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from train_celm_neural_network import CELMTinyGPT

TOKENIZER_PATH = ROOT / "tokenizer-artifact" / "celm-tokenizer.json"
REPORT_PATH = ROOT / "tokenizer-artifact" / "training-report.json"
EXPECTED_SHA256 = "580e2a8b97841922c546978ce81b73e3a02ac35ee7b543234371f6daf5438e09"
EXPECTED_SPECIAL = {
    "<|endoftext|>": 0,
    "<|pad|>": 1,
    "<|unk|>": 2,
    "<|bos|>": 3,
    "<|eos|>": 4,
}

def main():
    assert TOKENIZER_PATH.is_file(), "tokenizer artifact missing"
    raw = TOKENIZER_PATH.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == EXPECTED_SHA256, f"tokenizer SHA mismatch: {digest}"

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    vocab_size = tokenizer.get_vocab_size()
    assert vocab_size == 32000, vocab_size
    model_json = json.loads(tokenizer.to_str())
    merge_count = len(model_json["model"]["merges"])
    assert merge_count == 31739, merge_count

    special_ids = {token: tokenizer.token_to_id(token) for token in EXPECTED_SPECIAL}
    assert special_ids == EXPECTED_SPECIAL, special_ids

    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    assert report["tokenizer_version"] == "celm-byte-bpe-0.3"
    assert report["corpus_integrity"]["record_count"] == 187673
    assert report["corpus_integrity"]["character_count"] == 264259439
    assert report["tokenizer"]["round_trip_passed"] is True

    samples = [
        "CELM is an English-first language model.",
        "Numbers 12345, punctuation?! and Unicode: café — naïve.",
        "Q: What is a tokenizer?\nA: It maps text to token IDs.",
        "Emoji and symbols: 🌍 🧠 ✓",
    ]
    encoded = [tokenizer.encode(s).ids for s in samples]
    for original, ids in zip(samples, encoded):
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        assert decoded == original, (original, decoded)

    pad_id = special_ids["<|pad|>"]
    eos_id = special_ids["<|eos|>"]
    model = CELMTinyGPT(vocab_size, seq_len=16, pad_id=pad_id)
    sequence = list(encoded[0]) + [eos_id]
    if len(sequence) < 17:
        sequence.extend([pad_id] * (17 - len(sequence)))
    x = torch.tensor([sequence[:16]], dtype=torch.long)
    y_values = sequence[1:17]
    y_values = [token if token != pad_id else -100 for token in y_values]
    y = torch.tensor([y_values], dtype=torch.long)
    assert x.shape == (1, 16) and y.shape == (1, 16)
    logits = model(x)
    assert logits.shape == (1, 16, vocab_size), tuple(logits.shape)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
    assert torch.isfinite(loss), loss.item()
    loss.backward()
    grad_count = sum(p.grad is not None for p in model.parameters())
    assert grad_count > 0, "no model gradients produced"

    print(json.dumps({
        "result": "success",
        "tokenizer_version": "celm-byte-bpe-0.3",
        "tokenizer_sha256": digest,
        "vocabulary_size": vocab_size,
        "merge_count": merge_count,
        "special_token_ids": special_ids,
        "round_trip_samples": len(samples),
        "model_logits_shape": list(logits.shape),
        "smoke_test_loss": float(loss.detach()),
        "parameters_with_gradients": grad_count,
        "full_training_started": False,
    }, indent=2))

if __name__ == "__main__":
    main()
