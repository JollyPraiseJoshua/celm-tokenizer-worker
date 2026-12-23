#!/usr/bin/env python3
"""Idempotently insert the validated CELM retrieval-decision dataset into celm.training_examples."""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path

from supabase import create_client

ROOT = Path(__file__).resolve().parents[1]
JSONL = ROOT / "celm-retrieval-decision-making-v4.jsonl"
MANIFEST = ROOT / "celm-retrieval-decision-making-v4-manifest.json"
VALIDATION = ROOT / "celm-retrieval-decision-making-v4-validation.json"
DATASET_ID = "b44d6813-4ed9-4887-98cd-38cb918cf25a"
EXPECTED = 50200
SOURCE_LABEL = "retrieval_decision_v4_1_automated_validation"
NAMESPACE = uuid.UUID("e74e09a2-8a2c-4d0b-8c89-5b9cc1a7a420")


def required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def load_and_verify():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    validation = json.loads(VALIDATION.read_text(encoding="utf-8"))
    if validation.get("passed") is not True or validation.get("errors") != []:
        raise RuntimeError("Automated validation did not pass; refusing insertion.")
    if manifest.get("record_count") != EXPECTED or validation.get("records") != EXPECTED:
        raise RuntimeError("Dataset record count is not exactly 50,200.")
    if manifest.get("held_out_evaluation_records_included") != 0:
        raise RuntimeError("Held-out evaluation records detected; refusing insertion.")
    if manifest.get("held_out_records_excluded") != 101:
        raise RuntimeError("Expected all 101 held-out evaluation records to be excluded.")
    if manifest.get("human_expert_reviewed") is not False:
        raise RuntimeError("Unexpected expert-review metadata; refusing insertion.")

    digest = hashlib.sha256()
    records = []
    seen_ids = set()
    with JSONL.open("rb") as stream:
        for raw in stream:
            if not raw.strip():
                continue
            digest.update(raw)
            record = json.loads(raw)
            record_id = record.get("id")
            if not record_id or record_id in seen_ids:
                raise RuntimeError(f"Missing or duplicate source record ID: {record_id}")
            seen_ids.add(record_id)
            records.append(record)
    if len(records) != EXPECTED:
        raise RuntimeError(f"Read {len(records)} records, expected {EXPECTED}.")
    if digest.hexdigest() != manifest.get("sha256_jsonl"):
        raise RuntimeError("JSONL SHA-256 does not match the validated manifest.")
    if any(r.get("quality_metadata", {}).get("held_out_evaluation_records_excluded") is not True for r in records):
        raise RuntimeError("A record is missing the held-out exclusion marker.")
    return records, digest.hexdigest()


def main():
    records, source_hash = load_and_verify()
    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))

    # Stable UUIDs make reruns safe; the original CELM-RDM4 ID remains in text_content.
    payload = []
    for record in records:
        text_content = json.dumps(record, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        payload.append({
            "id": str(uuid.uuid5(NAMESPACE, record["id"])),
            "dataset_id": DATASET_ID,
            "text_content": text_content,
            "source_label": SOURCE_LABEL,
            "review_status": "approved",
            "content_hash": hashlib.sha256(text_content.encode("utf-8")).hexdigest(),
            "content_type": "retrieval_decision",
            "quality_status": "passed",
            "char_count": len(text_content),
            "word_count": len(text_content.split()),
            "language_code": "en",
            "pretraining_split": "train",
            "approved_at": "now()",
        })

    batch_size = 250
    inserted_or_upserted = 0
    for start in range(0, len(payload), batch_size):
        batch = payload[start:start + batch_size]
        # Remove approved_at because PostgREST expects a timestamp, not a SQL expression.
        for row in batch:
            row["approved_at"] = None
        client.schema("celm").from_("training_examples").upsert(
            batch, on_conflict="id"
        ).execute()
        inserted_or_upserted += len(batch)
        print(f"Upserted {inserted_or_upserted}/{EXPECTED}", flush=True)

    # Verify actual persisted rows through paginated reads before updating dataset metadata.
    persisted = 0
    offset = 0
    page_size = 1000
    while True:
        response = (client.schema("celm").from_("training_examples")
            .select("id")
            .eq("dataset_id", DATASET_ID)
            .eq("source_label", SOURCE_LABEL)
            .range(offset, offset + page_size - 1)
            .execute())
        page = response.data or []
        persisted += len(page)
        if len(page) < page_size:
            break
        offset += page_size
    if persisted != EXPECTED:
        raise RuntimeError(f"Post-insert verification found {persisted} rows, expected {EXPECTED}.")

    client.schema("celm").from_("training_datasets").update({
        "record_count": persisted,
        "description": (
            "50,200 retrieval-decision training records, version 4.1-improved. "
            "Automated structural and consistency validation passed. Synthetic observations; "
            "no expert fact-checking performed. All 101 held-out evaluation records excluded. "
            f"Source SHA-256: {source_hash}"
        ),
    }).eq("id", DATASET_ID).execute()

    print(json.dumps({
        "status": "inserted_and_verified",
        "dataset_id": DATASET_ID,
        "inserted_or_upserted": inserted_or_upserted,
        "persisted_rows": persisted,
        "source_sha256": source_hash,
        "held_out_evaluation_records_included": 0,
        "held_out_records_excluded": 101,
        "human_expert_reviewed": False,
    }, indent=2))


if __name__ == "__main__":
    main()
