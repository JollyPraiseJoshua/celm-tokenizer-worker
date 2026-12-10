#!/usr/bin/env python3
"""Read-only audit of CELM's persisted tokenizer special-token IDs."""
import json, os
from pathlib import Path
from supabase import create_client
from tokenizers import Tokenizer

BUCKET = "celm-tokenizer-artifacts"
TOKENIZER_PATH = "celm-byte-bpe-0.1-dev/ba64d4716f14f401a63b9bf6571317b183df5d50111269af40cfedb7eb027f06/celm-tokenizer.json"
SPECIAL = ["<|endoftext|>", "<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>"]
ASSUMED = {"<|pad|>": 1, "<|eos|>": 4}

def main():
    client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"])
    raw = client.storage.from_(BUCKET).download(TOKENIZER_PATH)
    Path("tokenizer-audit").mkdir(exist_ok=True)
    path = Path("tokenizer-audit/celm-tokenizer.json")
    path.write_bytes(raw)
    tok = Tokenizer.from_file(str(path))
    vocab = tok.get_vocab()
    actual = {name: tok.token_to_id(name) for name in SPECIAL}
    report = {
        "experiment": "CELM persisted tokenizer special-token ID audit",
        "vocab_size": tok.get_vocab_size(),
        "special_token_ids": actual,
        "training_code_assumptions": ASSUMED,
        "assumptions_match": all(actual.get(k) == v for k, v in ASSUMED.items()),
        "assumed_pad_id_is_special": 1 in [actual[k] for k in SPECIAL],
        "assumed_eos_id_is_special": 4 in [actual[k] for k in SPECIAL],
        "id_1_token": next((t for t, i in vocab.items() if i == 1), None),
        "id_4_token": next((t for t, i in vocab.items() if i == 4), None),
        "round_trip_checks": [],
        "supabase_rows_read": False,
        "supabase_database_written": False,
        "held_out_101_record_set_read": False
    }
    for sample in ["CELM is an English-first language model.", "Q: What is a tokenizer?\nA: It converts text into token IDs.", "café — naïve 123"]:
        ids = tok.encode(sample).ids
        decoded = tok.decode(ids, skip_special_tokens=False)
        report["round_trip_checks"].append({"input": sample, "decoded": decoded, "passed": decoded == sample})
    report["round_trip_passed"] = all(x["passed"] for x in report["round_trip_checks"])
    Path("tokenizer-audit/report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["round_trip_passed"]:
        raise RuntimeError("Tokenizer round-trip failed.")
    if not report["assumptions_match"]:
        raise RuntimeError("Confirmed mismatch: language-model code uses incorrect special-token IDs.")

if __name__ == "__main__":
    main()
