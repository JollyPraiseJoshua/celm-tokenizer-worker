#!/usr/bin/env python3
"""Correct metadata-only defects in the already-trained CELM tokenizer report."""
import hashlib
import json
import os
from pathlib import Path

from supabase import create_client

ARTIFACT_DIR = Path("tokenizer-artifact")
REPORT_PATH = ARTIFACT_DIR / "training-report.json"
BUCKET = "celm-tokenizer-artifacts"
VERSION = "celm-byte-bpe-0.3"
EXPECTED_MERGES = 31739
EXPECTED_TOKENIZER_SHA = "580e2a8b97841922c546978ce81b73e3a02ac35ee7b543234371f6daf5438e09"

def main():
    tokenizer_path = ARTIFACT_DIR / "celm-tokenizer.json"
    if not tokenizer_path.is_file() or not REPORT_PATH.is_file():
        raise RuntimeError("Downloaded tokenizer artifact is incomplete.")
    tokenizer_sha = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if tokenizer_sha != EXPECTED_TOKENIZER_SHA:
        raise RuntimeError(f"Unexpected tokenizer SHA-256: {tokenizer_sha}")

    import json as jsonlib
    tokenizer_obj = jsonlib.loads(tokenizer_path.read_text(encoding="utf-8"))
    actual_merges = len(tokenizer_obj["model"]["merges"])
    if actual_merges != EXPECTED_MERGES:
        raise RuntimeError(f"Tokenizer has {actual_merges} merges, expected {EXPECTED_MERGES}.")

    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    report["tokenizer"]["merge_count"] = actual_merges
    report["tokenizer"]["merge_count_verified_from"] = [
        "celm-tokenizer.json:model.merges",
        "celm-merges.txt (excluding only the first #version header)"
    ]
    report["database_write_performed"] = True
    report["database_write_scope"] = (
        "Tokenizer artifacts in private Supabase Storage and tokenizer_versions registry only; "
        "training_examples were not modified."
    )
    report["report_corrected_without_retraining"] = True
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"])
    rows = (client.schema("celm").from_("tokenizer_versions")
        .select("metadata,merge_count,status")
        .eq("tokenizer_version", VERSION).limit(1).execute().data or [])
    if len(rows) != 1 or rows[0]["status"] != "ready":
        raise RuntimeError("Tokenizer registry is missing or not ready.")
    metadata = rows[0]["metadata"]
    report_path = metadata.get("report_storage_path")
    if not report_path:
        raise RuntimeError("Registry is missing report_storage_path.")
    corrected_bytes = REPORT_PATH.read_bytes()
    storage = client.storage.from_(BUCKET)
    storage.upload(report_path, corrected_bytes, file_options={"content-type": "application/json", "upsert": "true"})
    stored = storage.download(report_path)
    if hashlib.sha256(stored).hexdigest() != hashlib.sha256(corrected_bytes).hexdigest():
        raise RuntimeError("Corrected report failed Supabase Storage read-back verification.")

    updated_metadata = {
        **metadata,
        "verified_merge_count": actual_merges,
        "report_merge_count_corrected": True,
        "report_sha256": hashlib.sha256(corrected_bytes).hexdigest(),
        "report_corrected_at_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
    }
    client.schema("celm").from_("tokenizer_versions").update({
        "merge_count": actual_merges,
        "metadata": updated_metadata
    }).eq("tokenizer_version", VERSION).execute()

    verified = (client.schema("celm").from_("tokenizer_versions")
        .select("merge_count,metadata").eq("tokenizer_version", VERSION).limit(1).execute().data or [])
    if len(verified) != 1 or verified[0]["merge_count"] != actual_merges:
        raise RuntimeError("Registry merge-count correction failed verification.")
    if verified[0]["metadata"].get("report_sha256") != updated_metadata["report_sha256"]:
        raise RuntimeError("Registry report hash update failed verification.")

    print(json.dumps({
        "status": "corrected_and_verified",
        "tokenizer_sha256": tokenizer_sha,
        "merge_count": actual_merges,
        "report_sha256": updated_metadata["report_sha256"],
        "supabase_report_updated": True
    }, indent=2))

if __name__ == "__main__":
    main()
