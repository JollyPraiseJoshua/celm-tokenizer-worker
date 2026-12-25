#!/usr/bin/env python3
"""Import the validated CELM Internet Retrieval Competence v1.1 artifact into celm.training_examples."""
from __future__ import annotations
import hashlib, json, os, uuid
from pathlib import Path
from supabase import create_client

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "celm-internet-retrieval-competence-v1.jsonl"
MANIFEST = ROOT / "celm-internet-retrieval-competence-v1-manifest.json"
VALIDATION = ROOT / "celm-internet-retrieval-competence-v1-validation.json"
EXPECTED = 50200
DATASET_ID = "6a9c0d73-9e30-5cc5-bc9e-1b0c7d8a4f11"
SOURCE_LABEL = "internet_retrieval_competence_v1_1_automated_validation"
NAMESPACE = uuid.UUID("e74e09a2-8a2c-4d0b-8c89-5b9cc1a7a420")

def required(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value

def load_and_verify():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    validation = json.loads(VALIDATION.read_text(encoding="utf-8"))
    if validation.get("passed") is not True or validation.get("errors") != []:
        raise RuntimeError("Validation did not pass; refusing import.")
    if manifest.get("dataset") != "CELM Internet Retrieval Competence Dataset" or manifest.get("version") != "1.1":
        raise RuntimeError("Unexpected dataset identity/version.")
    if manifest.get("record_count") != EXPECTED or validation.get("records") != EXPECTED:
        raise RuntimeError("Dataset does not contain exactly 50,200 records.")
    if manifest.get("held_out_evaluation_records_included") != 0 or manifest.get("held_out_records_excluded") != 101:
        raise RuntimeError("Held-out evaluation exclusion check failed.")
    if manifest.get("human_expert_reviewed") is not False:
        raise RuntimeError("Expert-review disclosure mismatch.")
    digest = hashlib.sha256()
    records, seen = [], set()
    with DATA.open("rb") as stream:
        for raw in stream:
            if not raw.strip():
                continue
            digest.update(raw)
            record = json.loads(raw)
            rid = record.get("id")
            if not rid or rid in seen:
                raise RuntimeError(f"Missing/duplicate source record id: {rid}")
            seen.add(rid)
            if record.get("dataset") != manifest["dataset"] or record.get("version") != "1.1":
                raise RuntimeError(f"Dataset/version mismatch for record {rid}")
            if record.get("quality_metadata", {}).get("held_out_evaluation_records_excluded") is not True:
                raise RuntimeError(f"Held-out exclusion marker missing for {rid}")
            records.append(record)
    if len(records) != EXPECTED or digest.hexdigest() != manifest.get("sha256_jsonl"):
        raise RuntimeError("Record count or source SHA-256 verification failed.")
    return records, digest.hexdigest(), manifest

def main():
    records, source_hash, manifest = load_and_verify()
    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))
    client.schema("celm").from_("training_datasets").upsert({
        "id": DATASET_ID,
        "name": "CELM Internet Retrieval Competence Dataset v1.1",
        "description": (
            "50,200 internet retrieval competence records across ten retrieval skills. "
            "Automated structural and task-semantic validation passed. Includes 12 records linked "
            "to actual read-only retrieval gateway observations; remaining records are explicitly "
            "synthetic training scenarios. Human expert review was not performed. All 101 held-out "
            f"evaluation records were excluded. Source SHA-256: {source_hash}"
        ),
        "format": "utf-8-text",
        "license_or_permission": "Original generated training scenarios and limited live gateway observation summaries; no human expert fact-checking. Provenance and synthetic/live status retained inside each JSON record.",
        "record_count": 0,
        "status": "draft"
    }, on_conflict="id").execute()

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
            "content_type": "internet_retrieval_competence",
            "quality_status": "passed",
            "char_count": len(text_content),
            "word_count": len(text_content.split()),
            "language_code": "en",
            "pretraining_split": "train",
            "approved_at": None,
            "batch_id": None
        })

    batch_size = 250
    written = 0
    for start in range(0, len(payload), batch_size):
        batch = payload[start:start + batch_size]
        client.schema("celm").from_("training_examples").upsert(batch, on_conflict="id").execute()
        written += len(batch)
        print(f"Upserted {written}/{EXPECTED}", flush=True)

    persisted, offset, page_size = 0, 0, 1000
    while True:
        response = (client.schema("celm").from_("training_examples")
            .select("id")
            .eq("dataset_id", DATASET_ID)
            .eq("source_label", SOURCE_LABEL)
            .range(offset, offset + page_size - 1).execute())
        page = response.data or []
        persisted += len(page)
        if len(page) < page_size:
            break
        offset += page_size
    if persisted != EXPECTED:
        raise RuntimeError(f"Post-import verification found {persisted} rows; expected {EXPECTED}.")

    client.schema("celm").from_("training_datasets").update({
        "record_count": persisted,
        "description": (
            "50,200 internet retrieval competence records across ten retrieval skills. "
            "Automated structural and task-semantic validation passed. Includes 12 records linked "
            "to actual read-only retrieval gateway observations; remaining records are explicitly "
            "synthetic training scenarios. Human expert review was not performed. All 101 held-out "
            f"evaluation records were excluded. Source SHA-256: {source_hash}"
        )
    }).eq("id", DATASET_ID).execute()
    print(json.dumps({
        "status": "inserted_and_verified",
        "dataset_id": DATASET_ID,
        "source_label": SOURCE_LABEL,
        "upserted": written,
        "persisted_rows": persisted,
        "source_sha256": source_hash,
        "held_out_evaluation_records_included": 0,
        "held_out_records_excluded": 101,
        "human_expert_reviewed": False
    }, indent=2))

if __name__ == "__main__":
    main()
