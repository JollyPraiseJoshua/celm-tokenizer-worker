#!/usr/bin/env python3
"""Verify CELM 0.3 tokenizer compatibility with the existing TinyGPT network."""
import os
import torch
from supabase import create_client
from experiments.train_tiny_lm import (
    OUT, BUCKET, TOKENIZER_VERSION, PAD_ID, EOS_ID, TinyGPT,
    load_tokenizer, required,
)

def main():
    torch.set_num_threads(2)
    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))
    tokenizer = load_tokenizer(client)
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size != 32000:
        raise RuntimeError(f"Expected 32000 vocabulary entries, found {vocab_size}.")
    samples = [
        "CELM uses a byte-level BPE tokenizer.",
        "Unfamiliar words, punctuation, numbers 12345, and Unicode café — naïve.",
        "Question: What is a neural network?\\nAnswer: A network of learned parameters."
    ]
    for sample in samples:
        decoded = tokenizer.decode(tokenizer.encode(sample).ids)
        if decoded != sample:
            raise RuntimeError(f"Tokenizer round-trip mismatch: {sample!r} != {decoded!r}")
    model = TinyGPT(vocab_size, seq_len=128)
    if model.token.num_embeddings != vocab_size:
        raise RuntimeError("Token embedding vocabulary dimension does not match tokenizer.")
    if model.head.out_features != vocab_size:
        raise RuntimeError("Output projection dimension does not match tokenizer.")
    ids = tokenizer.encode(samples[-1]).ids
    if not ids or max(ids) >= vocab_size or min(ids) < 0:
        raise RuntimeError("Tokenizer emitted token IDs outside the model vocabulary.")
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor([ids], dtype=torch.long))
    if logits.shape != (1, len(ids), vocab_size):
        raise RuntimeError(f"Unexpected model output shape: {tuple(logits.shape)}")
    if not torch.isfinite(logits).all():
        raise RuntimeError("Neural network returned non-finite logits.")
    print({
        "status": "passed",
        "tokenizer_version": TOKENIZER_VERSION,
        "vocab_size": vocab_size,
        "special_tokens": {
            "pad": tokenizer.token_to_id("<|pad|>"),
            "eos": tokenizer.token_to_id("<|eos|>")
        },
        "round_trip_samples": len(samples),
        "embedding_vocab_size": model.token.num_embeddings,
        "output_vocab_size": model.head.out_features,
        "logits_shape": list(logits.shape),
        "neural_network_training_performed": False
    })

if __name__ == "__main__":
    main()
