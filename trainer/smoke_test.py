"""Small offline smoke test for CELM's tokenizer implementation."""
from trainer.train_tokenizer import SPECIAL, base_vocab, byte_alphabet, train

samples = [
    "CELM is an English-first language model.",
    "Byte-level BPE learns frequent adjacent token pairs.",
    "Punctuation, numbers 12345, and Unicode: café — naïve.",
    "Q: What is a tokenizer?\nA: It converts text into token IDs.",
] * 8

tokenizer, metrics = train(samples)
vocab = tokenizer.get_vocab()
assert len(base_vocab()) == 261
assert all(token in vocab for token in SPECIAL)
assert all(char in vocab for char in byte_alphabet().values())
assert metrics["round_trip_passed"] is True
assert len(metrics["round_trip_checks"]) == 4
print("SMOKE TEST PASSED")
print(f"Vocabulary entries: {len(vocab)}")
print(f"Special token IDs: {metrics['special_token_ids']}")
