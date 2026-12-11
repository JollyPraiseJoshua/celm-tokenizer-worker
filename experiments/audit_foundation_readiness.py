#!/usr/bin/env python3
"""Read-only CELM foundation-corpus readiness audit. Never reads the protected test set."""
from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from supabase import create_client
from tokenizers import Tokenizer

GENERAL_DATASET_ID = "13df9c14-bcde-455d-a417-8018031a5f18"
QA_DATASET_ID = "05ed0fa6-6e6f-42ad-80d9-415c87abbc8f"
BUCKET = "celm-tokenizer-artifacts"
TOKENIZER_PATH = (
    "celm-byte-bpe-0.1-dev/"
    "ba64d4716f14f401a63b9bf6571317b183df5d50111269af40cfedb7eb027f06/"
    "celm-tokenizer.json"
)
PAD_ID, EOS_ID = 1, 4
PAGE_SIZE = 1000
OUT = Path(os.getenv("CELM_AUDIT_OUTPUT_DIR", "foundation-readiness-output"))
EXCLUDED_GENERAL_TYPES = {
    "literature_prose", "authorial_paratext", "authorial_poetry", "editorial_endnotes"
}


def required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def fetch_split(client, dataset_id: str, split: str):
    rows, offset = [], 0
    while True:
        response = (
            client.schema("celm").from_("training_examples")
            .select(
                "id,text_content,content_hash,pretraining_split,review_status,"
                "quality_status,content_type,source_label"
            )
            .eq("dataset_id", dataset_id)
            .eq("pretraining_split", split)
            .eq("review_status", "approved")
            .eq("quality_status", "passed")
            .order("id")
            .range(offset, offset + PAGE_SIZE - 1)
            .execute()
        )
        page = response.data or []
        rows.extend(page)
        if len(page) < PAGE_SIZE:
            break
        offset += PAGE_SIZE
    return rows


def validate_and_dedupe(rows, split_name):
    seen, kept = set(), []
    invalid, duplicates, empty = 0, 0, 0
    for row in rows:
        text = row.get("text_content")
        digest = row.get("content_hash")
        if not isinstance(text, str) or not text.strip():
            empty += 1
            continue
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            invalid += 1
            continue
        actual = hashlib.sha256(text.encode("utf-8")).hexdigest()
        # The stored hash is the database's normalized content hash. Do not
        # assume raw-text hashing is equivalent; validate shape and dedupe by it.
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        kept.append(row)
    return kept, {
        "rows_returned": len(rows), "unique_valid_rows": len(kept),
        "empty_rows": empty, "invalid_hash_rows": invalid,
        "duplicate_hash_rows": duplicates,
    }


def parse_qa(raw):
    if not isinstance(raw, str):
        return None
    patterns = (
        r"^\s*Question\s*:\s*(.*?)\s*Answer\s*:\s*(.*)$",
        r"^\s*Q\s*:\s*(.*?)\s*A\s*:\s*(.*)$",
        r"^\s*Instruction\s*:\s*(.*?)\s*Answer\s*:\s*(.*)$",
    )
    for pattern in patterns:
        match = re.match(pattern, raw.strip(), re.I | re.S)
        if match and match.group(1).strip() and match.group(2).strip():
            return match.group(1).strip(), match.group(2).strip()
    return None


def token_count(tokenizer, text):
    return len(tokenizer.encode(text).ids)


def summarize_lengths(values):
    if not values:
        return {"count": 0, "min": 0, "median": 0, "mean": 0, "p90": 0, "max": 0}
    ordered = sorted(values)
    p90_index = min(len(ordered) - 1, int(0.90 * len(ordered)))
    return {
        "count": len(values), "min": ordered[0],
        "median": statistics.median(ordered),
        "mean": round(statistics.mean(values), 2),
        "p90": ordered[p90_index], "max": ordered[-1],
    }


def main():
    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))
    tokenizer_bytes = client.storage.from_(BUCKET).download(TOKENIZER_PATH)
    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer_file = OUT / "celm-tokenizer.json"
    tokenizer_file.write_bytes(tokenizer_bytes)
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    if tokenizer.get_vocab_size() != 19474:
        raise RuntimeError(
            f"Persisted tokenizer vocabulary mismatch: expected 19474, "
            f"found {tokenizer.get_vocab_size()}"
        )
    if tokenizer.token_to_id("<|pad|>") != PAD_ID or tokenizer.token_to_id("<|eos|>") != EOS_ID:
        raise RuntimeError("Persisted tokenizer special-token IDs do not match the verified release.")

    raw = {}
    audits = {}
    for label, dataset_id in (("general", GENERAL_DATASET_ID), ("qa", QA_DATASET_ID)):
        raw[label] = {}
        audits[label] = {}
        for split in ("train", "validation"):
            rows = fetch_split(client, dataset_id, split)
            raw[label][split], audits[label][split] = validate_and_dedupe(rows, f"{label}_{split}")

    general_hashes = {
        row["content_hash"]
        for split in ("train", "validation")
        for row in raw["general"][split]
    }
    qa_hashes = {
        row["content_hash"]
        for split in ("train", "validation")
        for row in raw["qa"][split]
    }
    cross_dataset_overlap = len(general_hashes & qa_hashes)

    general_report = {}
    for split in ("train", "validation"):
        type_counts, type_tokens = Counter(), Counter()
        included_tokens, included_docs, excluded_docs = 0, 0, 0
        for row in raw["general"][split]:
            kind = row.get("content_type") or "uncategorized"
            text = row["text_content"].strip()
            count = token_count(tokenizer, text)
            type_counts[kind] += 1
            type_tokens[kind] += count
            if kind in EXCLUDED_GENERAL_TYPES:
                excluded_docs += 1
            else:
                included_docs += 1
                included_tokens += count
        general_report[split] = {
            "included_documents": included_docs,
            "excluded_pending_rights_or_quality_documents": excluded_docs,
            "included_tokens": included_tokens,
            "content_type_documents": dict(sorted(type_counts.items())),
            "content_type_tokens": dict(sorted(type_tokens.items())),
            "source_row_audit": audits["general"][split],
        }

    qa_report = {}
    for split in ("train", "validation"):
        parsed, skipped = 0, 0
        question_lengths, answer_lengths, full_lengths = [], [], []
        for row in raw["qa"][split]:
            pair = parse_qa(row["text_content"])
            if not pair:
                skipped += 1
                continue
            question, answer = pair
            parsed += 1
            question_lengths.append(token_count(tokenizer, question))
            answer_lengths.append(token_count(tokenizer, answer))
            full_lengths.append(token_count(tokenizer, row["text_content"]))
        qa_report[split] = {
            "approved_unique_rows": len(raw["qa"][split]),
            "parseable_instruction_records": parsed,
            "unparseable_records": skipped,
            "question_token_lengths": summarize_lengths(question_lengths),
            "answer_token_lengths": summarize_lengths(answer_lengths),
            "full_record_token_lengths": summarize_lengths(full_lengths),
            "source_row_audit": audits["qa"][split],
        }

    report = {
        "audit": "CELM foundation model corpus readiness",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer": {
            "version": "celm-byte-bpe-0.1-dev",
            "vocabulary_size": tokenizer.get_vocab_size(),
            "pad_token_id": PAD_ID, "eos_token_id": EOS_ID,
            "verified_release_manifest_expected": True,
        },
        "general_corpus": general_report,
        "instruction_corpus": qa_report,
        "cross_dataset_exact_hash_overlap": cross_dataset_overlap,
        "protected_test_set": {
            "dataset_id": "0179ee44-8de2-43c5-ba7a-9e3250e7fa5d",
            "read": False,
            "used_for_training_or_tuning": False,
        },
        "database_writes": False,
        "model_training": False,
        "interpretation": [
            "Token counts measure available material, not its educational quality or factual accuracy.",
            "Content-type balance is a rough proxy for domain balance; source/topic review is still required.",
            "The configured general-content exclusions follow the existing pilot's pending-rights/quality filter and must be reviewed before production use.",
            "A larger model must not be selected until corpus token volume, quality, compute and budget are considered together.",
        ],
    }
    report_path = OUT / "celm-foundation-readiness-report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "completed",
        "general_train_tokens": general_report["train"]["included_tokens"],
        "general_validation_tokens": general_report["validation"]["included_tokens"],
        "qa_train_parseable": qa_report["train"]["parseable_instruction_records"],
        "qa_validation_parseable": qa_report["validation"]["parseable_instruction_records"],
        "cross_dataset_hash_overlap": cross_dataset_overlap,
        "protected_test_set_read": False,
        "database_writes": False,
    }, flush=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"CELM FOUNDATION READINESS AUDIT FAILED: {exc}", file=sys.stderr)
        raise
