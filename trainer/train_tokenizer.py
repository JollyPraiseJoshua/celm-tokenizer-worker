#!/usr/bin/env python3
"""Train CELM byte-level BPE from the indexed, prepared Supabase snapshot; perform no DB writes."""
from __future__ import annotations
import hashlib, json, os, re, sys, unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from supabase import create_client
from tokenizers import AddedToken, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("CELM_OUTPUT_DIR", str(ROOT / "output")))
VIEW = "tokenizer_training_snapshot_v1"
BUCKET = "celm-tokenizer-artifacts"
VERSION = os.getenv("CELM_TOKENIZER_VERSION", "celm-byte-bpe-0.3")
EXPECTED_RECORDS = int(os.getenv("CELM_EXPECTED_RECORDS", "34075"))
EXPECTED_CHARS = int(os.getenv("CELM_EXPECTED_CHARACTERS", "22436836"))
VOCAB_SIZE = int(os.getenv("CELM_VOCAB_SIZE", "32000"))
MIN_FREQ = int(os.getenv("CELM_MIN_FREQUENCY", "2"))
PAGE_SIZE = int(os.getenv("CELM_PAGE_SIZE", "1000"))
SPECIAL = ["<|endoftext|>", "<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>"]

def env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value

def byte_alphabet() -> dict[int, str]:
    visible = (list(range(ord("!"), ord("~")+1)) +
               list(range(ord("¡"), ord("¬")+1)) +
               list(range(ord("®"), ord("ÿ")+1)))
    codepoints = visible.copy()
    extra = 0
    for b in range(256):
        if b not in visible:
            visible.append(b); codepoints.append(256+extra); extra += 1
    return {b: chr(cp) for b, cp in zip(visible, codepoints)}

def base_vocab() -> dict[str, int]:
    mapping = byte_alphabet()
    vocab = {mapping[b]: b for b in range(256)}
    vocab.update({token: 256+i for i, token in enumerate(SPECIAL)})
    if len(vocab) != 261:
        raise RuntimeError("Base vocabulary is not 261 tokens.")
    return vocab

def norm_hash(text: str) -> str:
    normalized = unicodedata.normalize("NFC", re.sub(r"[ \t\n\r\f\v]+", " ", text.strip(" ")))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

def fetch_rows(client) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    last_hash: str | None = None
    while True:
        query = (client.schema("celm").from_(VIEW)
                 .select("text_content,content_hash,char_count")
                 .order("content_hash").limit(PAGE_SIZE))
        # Read from the indexed snapshot rather than the expensive deduplicating
        # UNION/window-function view. Keyset pagination uses its unique hash index.
        if last_hash is not None:
            query = query.gt("content_hash", last_hash)
        page = query.execute().data or []
        if not page:
            break
        rows.extend(page)
        last_hash = page[-1]["content_hash"]
        print(f"Fetched {len(rows):,} rows", flush=True)
        if len(page) < PAGE_SIZE:
            break
    return rows

def validate(rows: list[dict[str, Any]]) -> tuple[list[str], dict[str, Any]]:
    texts, hashes = [], []
    empty = invalid = mismatch = char_count_mismatch = 0
    chars = 0
    for row in rows:
        text = row.get("text_content")
        digest = row.get("content_hash")
        if not isinstance(text, str) or not text.strip():
            empty += 1; continue
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            invalid += 1; continue
        actual_chars = len(text)
        stored_chars = row.get("char_count")
        if not isinstance(stored_chars, int) or stored_chars != actual_chars:
            char_count_mismatch += 1
        if norm_hash(text) != digest:
            mismatch += 1; continue
        texts.append(text); hashes.append(digest); chars += actual_chars
    duplicates = len(hashes)-len(set(hashes))
    report = {"record_count":len(rows), "usable_record_count":len(texts),
              "character_count":chars, "empty_record_count":empty,
              "invalid_hash_count":invalid, "hash_mismatch_count":mismatch,
              "character_count_mismatch_count":char_count_mismatch,
              "duplicate_hash_count":duplicates, "expected_record_count":EXPECTED_RECORDS,
              "expected_character_count":EXPECTED_CHARS}
    problems = []
    if len(rows) != EXPECTED_RECORDS: problems.append(f"record count {len(rows)} != {EXPECTED_RECORDS}")
    if chars != EXPECTED_CHARS: problems.append(f"character count {chars} != {EXPECTED_CHARS}")
    for key in ("empty_record_count","invalid_hash_count","hash_mismatch_count",
                "character_count_mismatch_count","duplicate_hash_count"):
        if report[key]: problems.append(f"{key}={report[key]}")
    if len(texts) != len(rows): problems.append("some rows failed validation")
    if problems: raise RuntimeError("Corpus integrity check failed: "+"; ".join(problems))
    return texts, report

def check_base_ids(tokenizer: Tokenizer) -> dict[str, int]:
    vocab = tokenizer.get_vocab()
    special_ids: dict[str, int] = {}
    missing_special = [token for token in SPECIAL if token not in vocab]
    if missing_special:
        raise RuntimeError(f"Missing special tokens after training: {missing_special}")
    for token in SPECIAL:
        token_id = tokenizer.token_to_id(token)
        if token_id is None:
            raise RuntimeError(f"Special token has no ID: {token}")
        special_ids[token] = token_id
    byte_chars = list(byte_alphabet().values())
    missing_bytes = [char for char in byte_chars if char not in vocab]
    if missing_bytes:
        raise RuntimeError(f"Byte alphabet is incomplete: {len(missing_bytes)} byte tokens missing.")
    ids = list(vocab.values())
    if len(ids) != len(set(ids)):
        raise RuntimeError("Tokenizer vocabulary contains duplicate token IDs.")
    if sorted(ids) != list(range(len(ids))):
        raise RuntimeError("Tokenizer vocabulary IDs are not contiguous from zero.")
    return special_ids

def train(texts: list[str]) -> tuple[Tokenizer, dict[str, Any]]:
    tokenizer = Tokenizer(BPE(vocab=base_vocab(), merges=[], unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(vocab_size=VOCAB_SIZE, min_frequency=MIN_FREQ,
        special_tokens=[AddedToken(t, special=True, normalized=False) for t in SPECIAL],
        initial_alphabet=list(byte_alphabet().values()), show_progress=True)
    tokenizer.train_from_iterator(texts, trainer=trainer, length=len(texts))
    special_ids = check_base_ids(tokenizer)
    samples = [
        "CELM is an English-first language model.",
        "Byte-level BPE learns frequent adjacent token pairs.",
        "Punctuation, numbers 12345, and Unicode: café — naïve.",
        "Q: What is a tokenizer?\nA: It converts text into token IDs."
    ]
    checks = []
    for sample in samples:
        encoded = tokenizer.encode(sample)
        decoded = tokenizer.decode(encoded.ids, skip_special_tokens=False)
        checks.append({"input":sample,"decoded":decoded,
                       "token_count":len(encoded.ids),"passed":decoded == sample})
    if not all(x["passed"] for x in checks):
        raise RuntimeError("Tokenizer encode/decode round-trip test failed.")
    return tokenizer, {"vocab_size":len(tokenizer.get_vocab()),
        "special_token_ids":special_ids,"round_trip_checks":checks,"round_trip_passed":True}

def persist_artifacts(client, metrics: dict[str, Any], corpus_report: dict[str, Any], merge_count: int, report: dict[str, Any]) -> dict[str, Any]:
    tokenizer_path = OUT / "celm-tokenizer.json"
    vocab_path = OUT / "celm-vocab.json"
    merges_path = OUT / "celm-merges.txt"
    report_path = OUT / "training-report.json"
    tokenizer_bytes = tokenizer_path.read_bytes()
    tokenizer_sha256 = hashlib.sha256(tokenizer_bytes).hexdigest()
    prefix = f"{VERSION}/{tokenizer_sha256}"
    objects = {
        "tokenizer_storage_path": (f"{prefix}/celm-tokenizer.json", tokenizer_bytes, "application/json"),
        "vocab_storage_path": (f"{prefix}/celm-vocab.json", vocab_path.read_bytes(), "application/json"),
        "merges_storage_path": (f"{prefix}/celm-merges.txt", merges_path.read_bytes(), "text/plain"),
        "report_storage_path": (f"{prefix}/training-report.json", report_path.read_bytes(), "application/json"),
    }
    storage = client.storage.from_(BUCKET)
    for _, (path, body, content_type) in objects.items():
        storage.upload(path, body, file_options={"content-type": content_type, "upsert": "true"})
    # Read the tokenizer back from private Storage and verify byte-for-byte identity.
    downloaded = storage.download(objects["tokenizer_storage_path"][0])
    if hashlib.sha256(downloaded).hexdigest() != tokenizer_sha256:
        raise RuntimeError("Stored tokenizer verification failed: SHA-256 mismatch.")
    metadata = {
        **{key: path for key, (path, _, _) in objects.items()},
        "tokenizer_sha256": tokenizer_sha256,
        "special_token_ids": metrics["special_token_ids"],
        "round_trip_passed": metrics["round_trip_passed"],
        "source_view": f"celm.{VIEW}",
        "training_character_count": corpus_report["character_count"],
    }
    row = {
        "tokenizer_version": VERSION,
        "algorithm": "byte_level_bpe",
        "status": "ready",
        "base_vocab_size": 256,
        "special_token_count": len(SPECIAL),
        "vocab_size": metrics["vocab_size"],
        "merge_count": merge_count,
        "training_record_count": corpus_report["record_count"],
        "min_pair_frequency": MIN_FREQ,
        "metadata": metadata,
        "trained_at": report["trained_at_utc"],
    }
    client.schema("celm").from_("tokenizer_versions").upsert(
        row, on_conflict="tokenizer_version"
    ).execute()
    persisted = (client.schema("celm").from_("tokenizer_versions")
        .select("tokenizer_version,status,vocab_size,metadata")
        .eq("tokenizer_version", VERSION).limit(1).execute().data or [])
    if len(persisted) != 1 or persisted[0]["status"] != "ready":
        raise RuntimeError("Tokenizer metadata registration could not be verified.")
    if persisted[0]["metadata"].get("tokenizer_sha256") != tokenizer_sha256:
        raise RuntimeError("Tokenizer metadata SHA-256 verification failed.")
    return metadata

def main() -> int:
    if VOCAB_SIZE < 261 or MIN_FREQ < 1 or PAGE_SIZE < 1:
        raise RuntimeError("Invalid vocabulary size, minimum frequency, or page size.")
    print(f"Training {VERSION} from celm.{VIEW}")
    client = create_client(env("SUPABASE_URL"), env("SUPABASE_SERVICE_ROLE_KEY"))
    rows = fetch_rows(client)
    texts, corpus_report = validate(rows)
    print("Corpus integrity checks passed.")
    tokenizer, metrics = train(texts)
    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(OUT/"celm-tokenizer.json"))
    tokenizer.model.save(str(OUT), "celm")
    vocab_file, merges_file = OUT/"celm-vocab.json", OUT/"celm-merges.txt"
    if not vocab_file.exists() or not merges_file.exists():
        raise RuntimeError("Expected BPE vocab/merge artifacts were not exported.")
    merge_lines = merges_file.read_text(encoding="utf-8").splitlines()
    # The first line is the format header. BPE rules may legitimately begin with #.
    merge_count = len(merge_lines) - (1 if merge_lines and merge_lines[0].startswith("#version:") else 0)
    model_merge_count = len(json.loads(tokenizer.to_str())["model"]["merges"])
    if merge_count != model_merge_count:
        raise RuntimeError(f"Exported merge count {merge_count} != tokenizer model merge count {model_merge_count}.")
    report = {"tokenizer_version":VERSION,"algorithm":"byte_level_bpe","language":"English",
        "trained_at_utc":datetime.now(timezone.utc).isoformat(),
        "source_view":f"celm.{VIEW}","corpus_integrity":corpus_report,
        "tokenizer":{**metrics,"merge_count":merge_count,"configured_vocab_size":VOCAB_SIZE,
                     "minimum_pair_frequency":MIN_FREQ,"base_byte_tokens":256,
                     "special_tokens":SPECIAL},
        "database_write_performed":True,"database_write_scope":"tokenizer artifacts in private Storage and tokenizer_versions registry only; training_examples unchanged","held_out_evaluation_set_used":False,
        "notes":["Only the prepared training view is read.",
                 "Validation and held-out test records are not fetched.",
                 "Review artifacts before database persistence or language-model training."]}
    (OUT/"training-report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False )+"\n",encoding="utf-8")
    storage_metadata = persist_artifacts(client, metrics, corpus_report, merge_count, report)
    print(json.dumps({"records":len(rows),"characters":corpus_report["character_count"],
                      "vocab_size":metrics["vocab_size"],"merge_count":merge_count,
                      "storage_persisted":True,"tokenizer_sha256":storage_metadata["tokenizer_sha256"]},indent=2))
    return 0

if __name__ == "__main__":
    try: raise SystemExit(main())
    except Exception as exc:
        print(f"TRAINING FAILED: {exc}",file=sys.stderr)
        raise
