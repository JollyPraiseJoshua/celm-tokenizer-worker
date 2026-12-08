import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = os.environ["SUPABASE_URL"].rstrip("/")
KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
VERSION = "celm-byte-bpe-0.1-dev"
# Verification reads use deterministic 1,000-row pagination below.
# Replacement clears child merge rows before parent token rows.
ARTIFACT_ZIP = Path("tokenizer-artifact/celm-tokenizer-artifacts.zip")
RUN_REPORT_EXPECTED_RECORDS = 22682
RUN_REPORT_EXPECTED_CHARS = 6946012
EVALUATION_RECORDS = 101
ARTIFACT_RUN_ID = "47893750163"

def request(method, url, data=None, headers=None, expected=(200, 201, 204)):
    body = None if data is None else (data if isinstance(data, bytes) else json.dumps(data).encode())
    h = {"apikey": KEY, "Authorization": f"Bearer {KEY}"}
    if body is not None and not any(k.lower() == "content-type" for k in (headers or {})):
        h["Content-Type"] = "application/json"
    h.update(headers or {})
    req = urllib.request.Request(url, data=body, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            payload = resp.read()
            if resp.status not in expected:
                raise RuntimeError(f"{method} {url} returned {resp.status}")
            return resp.status, payload
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:1200]
        raise RuntimeError(f"{method} {url} returned HTTP {e.code}: {detail}") from e

def rest_url(path):
    return f"{BASE_URL}/rest/v1/{path}"

def storage_url(path):
    return f"{BASE_URL}/storage/v1/{path}"

def fetch_all_rows(table, version_filter, order_column, expected_count, page_size=1000):
    """
    Read a complete result set despite the Supabase/PostgREST maximum-row cap.
    Use deterministic ordering and explicit offset pagination; fail closed if
    the number of rows differs from the artifact's expected count.
    """
    rows = []
    offset = 0
    encoded_version = urllib.parse.quote(VERSION, safe="")
    while True:
        query = (
            f"{table}?select={order_column}"
            f"&tokenizer_version=eq.{encoded_version}"
            f"&order={order_column}.asc&limit={page_size}&offset={offset}"
        )
        _, payload = request(
            "GET", rest_url(query),
            headers={"Accept-Profile": "celm"}, expected=(200,)
        )
        page = json.loads(payload)
        if not isinstance(page, list):
            raise RuntimeError(f"Unexpected verification response for {table}: expected a list.")
        rows.extend(page)
        if len(page) < page_size:
            break
        offset += len(page)
        if offset > expected_count + page_size:
            raise RuntimeError(f"Pagination safety stop for {table}: received too many rows.")
    if len(rows) != expected_count:
        raise RuntimeError(
            f"{table} verification failed: expected {expected_count} rows, retrieved {len(rows)}."
        )
    values = [row[order_column] for row in rows]
    if len(set(values)) != expected_count:
        raise RuntimeError(f"{table} verification failed: duplicate {order_column} values.")
    return rows

def main():
    artifact_dir = Path("tokenizer-artifact")
    if ARTIFACT_ZIP.exists():
        with zipfile.ZipFile(ARTIFACT_ZIP) as z:
            raw_tokenizer = z.read("celm-tokenizer.json")
            vocab = json.loads(raw_tokenizer)["model"]["vocab"]
            merges = json.loads(raw_tokenizer)["model"]["merges"]
            report = json.loads(z.read("training-report.json"))
            files = {name: z.read(name) for name in z.namelist() if not name.endswith("/")}
    elif (artifact_dir / "celm-tokenizer.json").exists():
        # gh run download extracts artifact files into the target directory.
        raw_tokenizer = (artifact_dir / "celm-tokenizer.json").read_bytes()
        vocab = json.loads(raw_tokenizer)["model"]["vocab"]
        merges = json.loads(raw_tokenizer)["model"]["merges"]
        report = json.loads((artifact_dir / "training-report.json").read_bytes())
        files = {p.name: p.read_bytes() for p in artifact_dir.iterdir() if p.is_file()}
    else:
        raise RuntimeError(
            f"Missing tokenizer artifact files in {artifact_dir}; "
            "expected celm-tokenizer.json and training-report.json."
        )

    integrity = report["corpus_integrity"]
    metrics = report["tokenizer"]
    if len(vocab) != 19474 or len(merges) != 19213:
        raise RuntimeError(f"Unexpected artifact sizes: vocab={len(vocab)}, merges={len(merges)}")
    if integrity["record_count"] != RUN_REPORT_EXPECTED_RECORDS or integrity["character_count"] != RUN_REPORT_EXPECTED_CHARS:
        raise RuntimeError("Training report corpus totals do not match the audited corpus.")
    if not metrics["round_trip_passed"] or report["database_write_performed"] or report["held_out_evaluation_set_used"]:
        raise RuntimeError("Training report flags do not meet safe-import expectations.")

    id_to_token = {int(token_id): token for token, token_id in vocab.items()}
    if sorted(id_to_token) != list(range(len(vocab))):
        raise RuntimeError("Vocabulary IDs are not contiguous and unique.")
    if len(set(vocab)) != len(vocab):
        raise RuntimeError("Vocabulary token strings are not unique.")

    # Let PostgreSQL generate the identity primary key. The stable
    # tokenizer_version + token_id unique key is used for safe upserts.
    token_rows = [
        {"tokenizer_version": VERSION, "token": token, "token_id": token_id}
        for token, token_id in vocab.items()
    ]
    merge_rows = []
    for rank, pair in enumerate(merges):
        if not isinstance(pair, list) or len(pair) != 2:
            raise RuntimeError(f"Malformed merge at rank {rank}: {pair!r}")
        left, right = pair
        merged = left + right
        if left not in vocab or right not in vocab or merged not in vocab:
            raise RuntimeError(f"Merge {rank} references missing vocabulary token(s): {pair!r}")
        merge_rows.append({
            "tokenizer_version": VERSION,
            "merge_rank": rank,
            "left_token_id": int(vocab[left]),
            "right_token_id": int(vocab[right]),
            "merged_token_id": int(vocab[merged]),
            "pair_frequency": None
        })

    # Create a private bucket if absent; never make it public.
    bucket_id = "celm-tokenizer-artifacts"
    status, payload = request("GET", storage_url("bucket"), expected=(200,))
    buckets = json.loads(payload)
    if not any(b.get("id") == bucket_id for b in buckets):
        request("POST", storage_url("bucket"), {
            "id": bucket_id, "name": bucket_id, "public": False,
            "file_size_limit": 10485760,
            "allowed_mime_types": ["application/zip", "application/json", "text/plain"]
        }, expected=(200, 201))

    artifact_hash = hashlib.sha256(raw_tokenizer).hexdigest()
    prefix = f"{VERSION}/{artifact_hash}"
    stored_paths = {}
    for name, content in files.items():
        path = f"{prefix}/{name}"
        encoded = urllib.parse.quote(path, safe="/")
        mime = "application/json" if name.endswith(".json") else ("text/plain" if name.endswith(".txt") else "application/zip")
        try:
            request("POST", storage_url(f"object/{bucket_id}/{encoded}"), content,
                    headers={"Content-Type": mime, "x-upsert": "false"}, expected=(200, 201))
        except RuntimeError as e:
            # Immutable path may already exist from a previous successful attempt.
            if "HTTP 409" not in str(e) and "Duplicate" not in str(e):
                raise
        _, downloaded = request("GET", storage_url(f"object/{bucket_id}/{encoded}"), expected=(200,))
        if hashlib.sha256(downloaded).hexdigest() != hashlib.sha256(content).hexdigest():
            raise RuntimeError(f"Storage verification failed for {name}")
        stored_paths[name] = path

    # Replace only rows belonging to this tokenizer version. The original
    # 261-row draft has overlapping unique constraints on both token text and
    # token_id; merge-upsert on token_id alone cannot reconcile mismatched IDs.
    # A dated archive of the original tables was created before this import.
    token_filter = urllib.parse.quote(VERSION, safe="")
    # Merge rows reference token rows through foreign keys, so remove the
    # dependent merge rows first, then the referenced token rows.
    request("DELETE", rest_url("tokenizer_merges?tokenizer_version=eq." + token_filter),
            headers={"Content-Profile": "celm"}, expected=(200, 204))
    request("DELETE", rest_url("tokenizer_tokens?tokenizer_version=eq." + token_filter),
            headers={"Content-Profile": "celm"}, expected=(200, 204))

    # Insert the complete canonical trained vocabulary after clearing only this
    # version's rows. Other tokenizer versions are untouched.
    token_endpoint = rest_url("tokenizer_tokens")
    for start in range(0, len(token_rows), 400):
        batch = token_rows[start:start + 400]
        request("POST", token_endpoint, batch, headers={
            "Content-Profile": "celm",
            "Prefer": "return=minimal"
        }, expected=(200, 201, 204))

    merge_endpoint = rest_url("tokenizer_merges")
    for start in range(0, len(merge_rows), 400):
        batch = merge_rows[start:start + 400]
        request("POST", merge_endpoint, batch, headers={
            "Content-Profile": "celm",
            "Prefer": "return=minimal"
        }, expected=(200, 201, 204))

    # Verify every row using deterministic 1,000-row pages. Supabase/PostgREST
    # may cap each response at 1,000 rows even when a larger limit is requested.
    saved_tokens = fetch_all_rows(
        "tokenizer_tokens", VERSION, "token_id", len(vocab)
    )
    saved_merges = fetch_all_rows(
        "tokenizer_merges", VERSION, "merge_rank", len(merges)
    )

    metadata = {
        "language": "English",
        "description": "Trained byte-level BPE tokenizer; exact held-out reconstruction evaluation passed.",
        "implementation": "CELM Tokenizer v0.1 development package",
        "training_records": integrity["record_count"],
        "training_characters": integrity["character_count"],
        "training_corpus_view": "celm.tokenizer_training_corpus_v1",
        "training_selection": "train split only; review_status approved; quality_status passed; Q&A pilot plus CELM-original prose with original_content rights status",
        "deduplication": "Exact duplicate content_hash records deduplicated in tokenizer feed only; original database records preserved",
        "excluded": "Validation and held-out test records; classic literature pending edition-provenance review; open-license prose batches whose batch-level review notes remain pending",
        "configured_vocab_size": metrics["configured_vocab_size"],
        "actual_vocab_size": len(vocab),
        "special_token_ids": metrics["special_token_ids"],
        "round_trip_checks_passed": len(metrics["round_trip_checks"]),
        "held_out_evaluation": {
            "records": EVALUATION_RECORDS, "exact_round_trip_pass_count": EVALUATION_RECORDS,
            "hash_mismatch_count": 0, "failed_record_count": 0,
            "evaluation_run_id": "47898310842"
        },
        "artifact_storage_bucket": bucket_id,
        "artifact_storage_paths": stored_paths,
        "artifact_tokenizer_sha256": artifact_hash,
        "artifact_source_run_id": ARTIFACT_RUN_ID,
        "persisted_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    }
    version_url = rest_url("tokenizer_versions?tokenizer_version=eq." + urllib.parse.quote(VERSION))
    request("PATCH", version_url, {
        "status": "ready",
        "base_vocab_size": 256,
        "special_token_count": 5,
        "vocab_size": len(vocab),
        "merge_count": len(merges),
        "training_record_count": integrity["record_count"],
        "min_pair_frequency": metrics["minimum_pair_frequency"],
        "metadata": metadata,
        "trained_at": report["trained_at_utc"]
    }, headers={"Content-Profile": "celm", "Prefer": "return=minimal"}, expected=(200, 204))

    print(json.dumps({
        "success": True, "tokenizer_version": VERSION, "status": "ready",
        "vocabulary_rows_verified": len(saved_tokens), "merge_rows_verified": len(saved_merges),
        "vocab_size": len(vocab), "merge_count": len(merges),
        "private_storage_bucket": bucket_id, "stored_artifact_files": stored_paths,
        "artifact_sha256": artifact_hash
    }, indent=2))

if __name__ == "__main__":
    main()
