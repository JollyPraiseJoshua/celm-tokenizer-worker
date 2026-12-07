#!/usr/bin/env python3
"""Read-only evaluation of the trained CELM tokenizer on the held-out 101-record test set."""
from __future__ import annotations
import hashlib, json, os, re, sys, unicodedata
from datetime import datetime, timezone
from pathlib import Path

from supabase import create_client
from tokenizers import Tokenizer

DATASET_ID = "0179ee44-8de2-43c5-ba7a-9e3250e7fa5d"
EXPECTED_RECORDS = 101
ARTIFACT = Path("tokenizer-artifact/celm-tokenizer.json")
OUT = Path("evaluation-output")
PAGE_SIZE = 500

def required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value

def normalized_hash(value: str) -> str:
    normalized = unicodedata.normalize("NFC", re.sub(r"\\s+", " ", value.strip()))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

def fetch_test_records():
    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))
    rows, offset = [], 0
    while True:
        result = (client.schema("celm").from_("training_examples")
                  .select("id,text_content,content_hash,pretraining_split")
                  .eq("dataset_id", DATASET_ID)
                  .eq("pretraining_split", "test")
                  .order("id")
                  .range(offset, offset + PAGE_SIZE - 1).execute())
        page = result.data or []
        rows.extend(page)
        if len(page) < PAGE_SIZE:
            break
        offset += PAGE_SIZE
    return rows

def main():
    if not ARTIFACT.is_file():
        raise RuntimeError(f"Tokenizer artifact not found: {ARTIFACT}")
    tokenizer = Tokenizer.from_file(str(ARTIFACT))
    rows = fetch_test_records()
    if len(rows) != EXPECTED_RECORDS:
        raise RuntimeError(f"Expected {EXPECTED_RECORDS} held-out test records; found {len(rows)}")
    results = []
    total_chars = total_utf8_bytes = total_tokens = 0
    failures = empty = hash_mismatches = 0
    for row in rows:
        text = row.get("text_content")
        if not isinstance(text, str) or not text.strip():
            empty += 1
            results.append({"record_id": row.get("id"), "passed": False, "reason": "empty_text"})
            continue
        digest = row.get("content_hash")
        hash_ok = isinstance(digest, str) and normalized_hash(text) == digest
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded.ids, skip_special_tokens=False)
        round_trip = decoded == text
        passed = hash_ok and round_trip
        if not hash_ok:
            hash_mismatches += 1
        if not passed:
            failures += 1
        chars, byte_count, token_count = len(text), len(text.encode("utf-8")), len(encoded.ids)
        total_chars += chars
        total_utf8_bytes += byte_count
        total_tokens += token_count
        results.append({
            "record_id": row.get("id"),
            "character_count": chars,
            "utf8_byte_count": byte_count,
            "token_count": token_count,
            "tokens_per_character": round(token_count / chars, 5) if chars else None,
            "tokens_per_1000_characters": round(token_count * 1000 / chars, 2) if chars else None,
            "hash_valid": hash_ok,
            "exact_round_trip": round_trip,
            "passed": passed
        })
    if empty:
        failures += empty
    report = {
        "evaluation": "CELM held-out tokenizer evaluation",
        "tokenizer_version": "celm-byte-bpe-0.1-dev",
        "tokenizer_artifact": str(ARTIFACT),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset_id": DATASET_ID,
        "expected_records": EXPECTED_RECORDS,
        "evaluated_records": len(rows),
        "all_records_are_test_split": all(r.get("pretraining_split") == "test" for r in rows),
        "empty_record_count": empty,
        "content_hash_mismatch_count": hash_mismatches,
        "failed_record_count": failures,
        "exact_round_trip_pass_count": sum(1 for r in results if r.get("exact_round_trip")),
        "total_characters": total_chars,
        "total_utf8_bytes": total_utf8_bytes,
        "total_tokens": total_tokens,
        "overall_tokens_per_character": round(total_tokens / total_chars, 5) if total_chars else None,
        "overall_tokens_per_1000_characters": round(total_tokens * 1000 / total_chars, 2) if total_chars else None,
        "database_write_performed": False,
        "training_performed": False,
        "test_records_used_for_training": False,
        "passed": failures == 0 and len(rows) == EXPECTED_RECORDS,
        "records": results
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tokenizer-evaluation-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2))
    if not report["passed"]:
        raise RuntimeError("Held-out tokenizer evaluation failed; see evaluation report.")
    print("HELD-OUT TOKENIZER EVALUATION PASSED")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"EVALUATION FAILED: {exc}", file=sys.stderr)
        raise
