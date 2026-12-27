#!/usr/bin/env python3
"""Train the first CELM neural-network model on the complete approved corpus."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer
from torch.utils.data import ConcatDataset
from celm_training_targets import build_task_training_sequences

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("CELM_NN_OUTPUT_DIR", str(ROOT / "neural-network-output")))
TOKENIZER_FILE = Path("tokenizer-artifact/celm-tokenizer.json")
TRAIN_VIEW = "tokenizer_training_snapshot_v1"
ADDITIONAL_TRAIN_VIEW = "tokenizer_validation_snapshot_v1"
EXPECTED_RAW_TRAIN_RECORDS = int(os.getenv("CELM_EXPECTED_RAW_TRAIN_RECORDS", "191414"))
EXPECTED_TRAIN_RECORDS = int(os.getenv("CELM_EXPECTED_TRAIN_RECORDS", "191214"))
EXPECTED_TRAIN_CHARS = int(os.getenv("CELM_EXPECTED_TRAIN_CHARS", "265682006"))
EXPECTED_VOCAB_SIZE = int(os.getenv("CELM_EXPECTED_VOCAB_SIZE", "32000"))
SEQ_LEN = int(os.getenv("CELM_SEQUENCE_LENGTH", "128"))
BATCH_SIZE = int(os.getenv("CELM_BATCH_SIZE", "16"))
EPOCHS = int(os.getenv("CELM_EPOCHS", "1"))
SEED = 20261215
IGNORE_ID = -100
EXPECTED_TOKENIZER_SHA256 = "580e2a8b97841922c546978ce81b73e3a02ac35ee7b543234371f6daf5438e09"


def required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def normalized_hash(text: str) -> str:
    normalized = unicodedata.normalize(
        "NFC", re.sub(r"[ \t\n\r\f\v]+", " ", text.strip(" "))
    )
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def fetch_view(client, view: str) -> list[dict]:
    """Fetch a snapshot using indexed keyset pagination, never growing OFFSETs."""
    rows: list[dict] = []
    last_hash: str | None = None
    page_size = 1000
    page_number = 0
    while True:
        query = (
            client.schema("celm")
            .from_(view)
            .select("training_example_id,dataset_id,text_content,content_hash,char_count")
        )
        if last_hash is not None:
            query = query.gt("content_hash", last_hash)
        response = (
            query.order("content_hash")
            .range(0, page_size - 1)
            .execute()
        )
        page = response.data or []
        if not page:
            break
        page_hashes = [row.get("content_hash") for row in page]
        if any(not isinstance(value, str) for value in page_hashes):
            raise RuntimeError(f"{view}: missing content_hash in fetched page")
        if last_hash is not None and page_hashes[0] <= last_hash:
            raise RuntimeError(f"{view}: keyset cursor did not advance")
        if any(a >= b for a, b in zip(page_hashes, page_hashes[1:])):
            raise RuntimeError(f"{view}: content_hash ordering is not strictly increasing")
        rows.extend(page)
        last_hash = page_hashes[-1]
        page_number += 1
        print(
            f"{view}: fetched {len(rows):,} records across {page_number} indexed pages",
            flush=True,
        )
        if len(page) < page_size:
            break
    return rows


def validate_combined_rows(rows: list[dict], expected_raw_count: int, expected_unique_count: int, expected_chars: int, label: str):
    # Validate every source row before deduplicating. Keep the first copy in
    # deterministic source order (original training snapshot, then former validation).
    unique_by_hash: dict[str, tuple[str, dict]] = {}
    duplicate_count = 0
    raw_chars = 0
    for row in rows:
        text = row.get("text_content")
        digest = row.get("content_hash")
        row_id = row.get("training_example_id")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(f"{label}: empty or invalid text at {row_id}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise RuntimeError(f"{label}: malformed SHA-256 at {row_id}")
        if normalized_hash(text) != digest:
            raise RuntimeError(f"{label}: canonical hash mismatch at {row_id}")
        if row.get("char_count") != len(text):
            raise RuntimeError(f"{label}: character count mismatch at {row_id}")
        raw_chars += len(text)
        previous = unique_by_hash.get(digest)
        if previous is not None:
            previous_normalized = unicodedata.normalize(
                "NFC", re.sub(r"[ \\t\\n\\r\\f\\v]+", " ", previous[0].strip(" "))
            )
            current_normalized = unicodedata.normalize(
                "NFC", re.sub(r"[ \\t\\n\\r\\f\\v]+", " ", text.strip(" "))
            )
            if previous_normalized != current_normalized:
                raise RuntimeError(f"{label}: SHA-256 collision or inconsistent duplicate {digest}")
            duplicate_count += 1
            continue
        unique_by_hash[digest] = (text, row)

    if len(rows) != expected_raw_count:
        raise RuntimeError(f"{label}: raw record count {len(rows)} != expected {expected_raw_count}")
    if len(unique_by_hash) != expected_unique_count:
        raise RuntimeError(f"{label}: unique record count {len(unique_by_hash)} != expected {expected_unique_count}")
    if duplicate_count != expected_raw_count - expected_unique_count:
        raise RuntimeError(f"{label}: duplicate count {duplicate_count} is inconsistent with expected overlap")
    texts = [text for text, _ in unique_by_hash.values()]
    chars = sum(len(text) for text in texts)
    if chars != expected_chars:
        raise RuntimeError(f"{label}: unique character count {chars} != expected {expected_chars}")
    dataset_counts: Counter[str] = Counter(str(row.get("dataset_id")) for _, row in unique_by_hash.values())
    return texts, set(unique_by_hash), {
        "raw_record_count": len(rows),
        "record_count": len(texts),
        "character_count": chars,
        "raw_character_count_including_duplicates": raw_chars,
        "unique_hash_count": len(unique_by_hash),
        "duplicate_overlap_count": duplicate_count,
        "records_by_dataset_id": dict(dataset_counts),
    }

class WindowDataset(Dataset):
    """Disk-backed token windows; avoids retaining millions of Python tensors in RAM."""
    def __init__(self, texts: list[str], tokenizer: Tokenizer, seq_len: int, eos_id: int, pad_id: int, cache_file: Path):
        import numpy as np
        self.seq_len = seq_len
        self.pad_id = pad_id
        self.cache_file = cache_file
        self.record_offsets: list[int] = []
        self.record_lengths: list[int] = []
        self.cumulative_windows: list[int] = []
        self.token_count = 0
        total_windows = 0
        with cache_file.open("wb") as stream:
            for index, text in enumerate(texts, start=1):
                ids = tokenizer.encode(text).ids
                ids.append(eos_id)
                if len(ids) < 2:
                    continue
                self.record_offsets.append(self.token_count)
                self.record_lengths.append(len(ids))
                windows = (len(ids) - 1 + seq_len - 1) // seq_len
                total_windows += windows
                self.cumulative_windows.append(total_windows)
                np.asarray(ids, dtype=np.uint32).tofile(stream)
                self.token_count += len(ids)
                if index % 5000 == 0:
                    print(f"Tokenized {index:,}/{len(texts):,} corpus records; {self.token_count:,} tokens cached", flush=True)
        if not self.cumulative_windows:
            raise RuntimeError("Tokenization produced no usable next-token windows.")
        self.tokens = np.memmap(cache_file, dtype=np.uint32, mode="r")
        self.window_count = total_windows
        print(f"Disk-backed token cache ready: {self.token_count:,} tokens, {self.window_count:,} windows", flush=True)

    def __len__(self):
        return self.window_count

    def __getitem__(self, index):
        from bisect import bisect_right
        import numpy as np
        record_index = bisect_right(self.cumulative_windows, index)
        previous_windows = self.cumulative_windows[record_index - 1] if record_index else 0
        local_window = index - previous_windows
        start = local_window * self.seq_len
        record_offset = self.record_offsets[record_index]
        record_length = self.record_lengths[record_index]
        available = min(self.seq_len + 1, record_length - start)
        chunk = np.asarray(self.tokens[record_offset + start:record_offset + start + available], dtype=np.int64)
        x = np.full(self.seq_len, self.pad_id, dtype=np.int64)
        y = np.full(self.seq_len, IGNORE_ID, dtype=np.int64)
        valid = max(0, len(chunk) - 1)
        if valid:
            x[:valid] = chunk[:-1]
            y[:valid] = chunk[1:]
        return torch.from_numpy(x), torch.from_numpy(y)



class TaskSequenceDataset(Dataset):
    """One supervised prompt/target sequence per item, with EOS supervised."""
    def __init__(self, sequences: list[list[int]], seq_len: int, eos_id: int, pad_id: int):
        self.sequences = sequences
        self.seq_len = seq_len
        self.eos_id = eos_id
        self.pad_id = pad_id

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        ids = self.sequences[index][:self.seq_len] + [self.eos_id]
        x = torch.full((self.seq_len,), self.pad_id, dtype=torch.long)
        y = torch.full((self.seq_len,), IGNORE_ID, dtype=torch.long)
        valid = min(self.seq_len, len(ids) - 1)
        if valid:
            x[:valid] = torch.tensor(ids[:valid], dtype=torch.long)
            y[:valid] = torch.tensor(ids[1:valid + 1], dtype=torch.long)
        return x, y

class CELMTinyGPT(nn.Module):
    def __init__(self, vocab_size: int, seq_len: int, pad_id: int, width: int = 128, layers: int = 2, heads: int = 4):
        super().__init__()
        self.pad_id = pad_id
        self.token = nn.Embedding(vocab_size, width, padding_idx=pad_id)
        self.position = nn.Embedding(seq_len, width)
        block = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=width * 4,
            dropout=0.1, batch_first=True, norm_first=True, activation="gelu"
        )
        self.blocks = nn.TransformerEncoder(block, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab_size, bias=False)
        self.head.weight = self.token.weight
        self.seq_len = seq_len
        nn.init.normal_(self.token.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token.weight[pad_id].zero_()

    def forward(self, ids):
        length = ids.size(1)
        causal_mask = torch.triu(
            torch.ones(length, length, device=ids.device, dtype=torch.bool), diagonal=1
        )
        padding_mask = ids.eq(self.pad_id)
        positions = torch.arange(length, device=ids.device)
        hidden = self.token(ids) + self.position(positions)
        hidden = self.blocks(hidden, mask=causal_mask, src_key_padding_mask=padding_mask)
        return self.head(self.norm(hidden))


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    target_tokens = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                ignore_index=IGNORE_ID,
                reduction="sum",
            )
            total_loss += float(loss.item())
            target_tokens += int(y.ne(IGNORE_ID).sum().item())
    if target_tokens == 0:
        raise RuntimeError("Validation has no target tokens.")
    mean_loss = total_loss / target_tokens
    return {
        "loss_per_token": mean_loss,
        "perplexity": math.exp(mean_loss) if mean_loss < 80 else None,
        "target_tokens": target_tokens,
    }


CHECKPOINT_BUCKET = os.getenv("CELM_CHECKPOINT_BUCKET", "celm-training-checkpoints")
CHECKPOINT_OBJECT = os.getenv("CELM_CHECKPOINT_OBJECT", "first-combined-corpus/latest.pt")

def ensure_checkpoint_bucket(client) -> None:
    """Create a private checkpoint bucket when it does not yet exist."""
    try:
        buckets = client.storage.list_buckets()
        names = {
            item.get("name") if isinstance(item, dict) else getattr(item, "name", None)
            for item in (buckets or [])
        }
        if CHECKPOINT_BUCKET not in names:
            client.storage.create_bucket(CHECKPOINT_BUCKET, options={"public": False})
            print(f"Created private Supabase Storage bucket: {CHECKPOINT_BUCKET}", flush=True)
        else:
            print(f"Using existing private checkpoint bucket: {CHECKPOINT_BUCKET}", flush=True)
    except Exception as exc:
        raise RuntimeError(f"Could not verify/create private checkpoint bucket: {exc}") from exc

# Keep every Storage object comfortably below the smallest common project upload
# caps. The manifest is published last, so readers never assemble a partial save.
CHECKPOINT_CHUNK_BYTES = 8 * 1024 * 1024
CHECKPOINT_MANIFEST = CHECKPOINT_OBJECT + ".manifest.json"


def _is_storage_not_found(exc: Exception) -> bool:
    message = str(exc).lower()
    return "not found" in message or ("object" in message and "exist" in message)


def restore_remote_checkpoint(client, local_path: Path) -> None:
    """Restore and verify a checkpoint published as independently sized objects."""
    bucket = client.storage.from_(CHECKPOINT_BUCKET)
    try:
        manifest_bytes = bucket.download(CHECKPOINT_MANIFEST)
    except Exception as exc:
        if _is_storage_not_found(exc):
            # Backward compatibility with checkpoints written by the original code.
            try:
                payload = bucket.download(CHECKPOINT_OBJECT)
            except Exception as legacy_exc:
                if _is_storage_not_found(legacy_exc):
                    print("No remote CELM recovery checkpoint found; starting a fresh run.", flush=True)
                    return
                raise RuntimeError(f"Could not download legacy CELM recovery checkpoint: {legacy_exc}") from legacy_exc
            temporary = local_path.with_suffix(local_path.suffix + ".download")
            temporary.write_bytes(payload)
            os.replace(temporary, local_path)
            print(f"Restored legacy CELM recovery checkpoint ({len(payload):,} bytes).", flush=True)
            return
        raise RuntimeError(f"Could not download CELM checkpoint manifest: {exc}") from exc

    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        if manifest.get("format") != "celm-checkpoint-chunks-v1":
            raise ValueError("unsupported checkpoint manifest format")
        parts = manifest.get("parts")
        if not isinstance(parts, list) or not parts:
            raise ValueError("checkpoint manifest has no parts")
        assembled = bytearray()
        for part in parts:
            name = part["name"]
            data = bucket.download(name)
            if len(data) != part["size"] or hashlib.sha256(data).hexdigest() != part["sha256"]:
                raise ValueError(f"checkpoint chunk failed integrity verification: {name}")
            assembled.extend(data)
        payload = bytes(assembled)
        if len(payload) != manifest["total_size"]:
            raise ValueError("assembled checkpoint size does not match manifest")
        if hashlib.sha256(payload).hexdigest() != manifest["sha256"]:
            raise ValueError("assembled checkpoint SHA-256 does not match manifest")
    except Exception as exc:
        raise RuntimeError(f"Could not restore verified CELM checkpoint: {exc}") from exc

    temporary = local_path.with_suffix(local_path.suffix + ".download")
    temporary.write_bytes(payload)
    os.replace(temporary, local_path)
    print(f"Restored verified CELM recovery checkpoint ({len(payload):,} bytes in {len(parts)} chunks).", flush=True)


def persist_remote_checkpoint(client, local_path: Path) -> None:
    """Upload checkpoint chunks, verify each, then atomically publish their manifest."""
    try:
        payload = local_path.read_bytes()
        bucket = client.storage.from_(CHECKPOINT_BUCKET)
        parts = []
        for index, start in enumerate(range(0, len(payload), CHECKPOINT_CHUNK_BYTES)):
            chunk = payload[start:start + CHECKPOINT_CHUNK_BYTES]
            name = f"{CHECKPOINT_OBJECT}.part-{index:05d}"
            bucket.upload(
                name, chunk,
                file_options={"upsert": "true", "content-type": "application/octet-stream"},
            )
            stored = bucket.download(name)
            digest = hashlib.sha256(chunk).hexdigest()
            if stored != chunk:
                raise RuntimeError(f"Storage verification failed for checkpoint chunk {index}.")
            parts.append({"name": name, "size": len(chunk), "sha256": digest})
            print(f"Verified remote checkpoint chunk {index + 1} ({len(chunk):,} bytes).", flush=True)

        manifest = {
            "format": "celm-checkpoint-chunks-v1",
            "total_size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "chunk_size": CHECKPOINT_CHUNK_BYTES,
            "parts": parts,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        bucket.upload(
            CHECKPOINT_MANIFEST,
            json.dumps(manifest, separators=(",", ":")).encode("utf-8"),
            file_options={"upsert": "true", "content-type": "application/json"},
        )
        # Read back the commit marker: its presence means every listed chunk was verified.
        stored_manifest = json.loads(bucket.download(CHECKPOINT_MANIFEST).decode("utf-8"))
        if stored_manifest != manifest:
            raise RuntimeError("Remote checkpoint manifest read-back did not match.")
    except Exception as exc:
        raise RuntimeError(f"Could not persist verified CELM recovery checkpoint to private storage: {exc}") from exc
    print(f"Durable CELM recovery checkpoint uploaded and verified ({len(parts)} chunks, {len(payload):,} bytes).", flush=True)

def save_recovery_checkpoint(path, model, optimizer, *, epoch, step, global_step, loss_sum, steps, target_tokens, history, config):
    """Atomically persist model, optimizer, RNG and exact loop position for resume."""
    payload = {
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "epoch": epoch,
        "step": step,
        "global_step": global_step,
        "loss_sum": loss_sum,
        "steps": steps,
        "target_tokens": target_tokens,
        "history": history,
        "torch_rng_state": torch.get_rng_state(),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    progress = {
        "status": "in_progress",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "epoch": epoch,
        "step_in_epoch": step,
        "global_step": global_step,
        "mean_batch_loss": loss_sum / max(steps, 1),
        "target_tokens_seen_in_epoch": target_tokens,
        "checkpoint": path.name,
        "resume_supported": True,
    }
    progress_path = path.parent / "training-progress.json"
    progress_tmp = progress_path.with_suffix(".json.tmp")
    progress_tmp.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
    os.replace(progress_tmp, progress_path)
    print(json.dumps({"event": "recovery_checkpoint_saved", **progress}), flush=True)


def main():
    if min(SEQ_LEN, BATCH_SIZE, EPOCHS) < 1:
        raise RuntimeError("Sequence length, batch size, and epochs must be positive.")
    if not TOKENIZER_FILE.is_file():
        raise RuntimeError(f"Missing verified tokenizer artifact: {TOKENIZER_FILE}")

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    device = torch.device("cpu")
    OUT.mkdir(parents=True, exist_ok=True)

    tokenizer_bytes = TOKENIZER_FILE.read_bytes()
    actual_tokenizer_sha256 = hashlib.sha256(tokenizer_bytes).hexdigest()
    if actual_tokenizer_sha256 != EXPECTED_TOKENIZER_SHA256:
        raise RuntimeError(f"Tokenizer SHA-256 mismatch: {actual_tokenizer_sha256}")
    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size != EXPECTED_VOCAB_SIZE:
        raise RuntimeError(f"Tokenizer vocabulary {vocab_size} != expected {EXPECTED_VOCAB_SIZE}")
    pad_id = tokenizer.token_to_id("<|pad|>")
    eos_id = tokenizer.token_to_id("<|eos|>")
    if pad_id is None or eos_id is None or pad_id == eos_id:
        raise RuntimeError("Tokenizer PAD/EOS special tokens are missing or invalid.")

    # Supabase is needed only by the training entry point. Keep the model's
    # architecture importable by inference without pulling in the training SDK.
    from supabase import create_client

    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))
    if os.getenv("CELM_REMOTE_CHECKPOINTS", "true").lower() == "true":
        ensure_checkpoint_bucket(client)
    train_rows = fetch_view(client, TRAIN_VIEW)
    additional_train_rows = fetch_view(client, ADDITIONAL_TRAIN_VIEW)
    all_training_rows = train_rows + additional_train_rows
    train_texts, train_hashes, train_audit = validate_combined_rows(
        all_training_rows, EXPECTED_RAW_TRAIN_RECORDS, EXPECTED_TRAIN_RECORDS,
        EXPECTED_TRAIN_CHARS, "combined training corpus"
    )
    original_split_counts = {
        "original_train_split_records": len(train_rows),
        "former_validation_split_records_now_in_training": len(additional_train_rows),
    }
    print("All approved train and former validation records are included; held-out 101-record evaluation set is not queried.", flush=True)

    # Shuffle records once, then tokenize them into a compact disk-backed cache.
    random.shuffle(train_texts)
    token_cache = OUT / "celm-training-tokens.bin"
    train_data = WindowDataset(train_texts, tokenizer, SEQ_LEN, eos_id, pad_id, token_cache)
    task_sequences, task_audit = build_task_training_sequences(train_texts, tokenizer, SEQ_LEN)
    if not task_sequences:
        raise RuntimeError("No prompt-target supervised examples were derived from the approved corpus.")
    task_data = TaskSequenceDataset(task_sequences, SEQ_LEN, eos_id, pad_id)
    combined_data = ConcatDataset([train_data, task_data])
    print(json.dumps({"event": "task_target_dataset_ready", **task_audit,
        "raw_language_windows": len(train_data), "supervised_task_examples": len(task_data),
        "combined_training_examples": len(combined_data)}, ensure_ascii=False), flush=True)
    train_loader = DataLoader(
        combined_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
        pin_memory=False
    )

    model = CELMTinyGPT(vocab_size, SEQ_LEN, pad_id).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.05)
    history = []
    steps_per_epoch = len(train_loader)
    checkpoint = OUT / "celm-neural-network.pt"
    recovery_checkpoint = OUT / "celm-resume-checkpoint.pt"
    if os.getenv("CELM_REMOTE_CHECKPOINTS", "true").lower() == "true":
        restore_remote_checkpoint(client, recovery_checkpoint)
    config = {
        "architecture": "CELMTinyGPT", "vocab_size": vocab_size,
        "sequence_length": SEQ_LEN, "width": 128, "layers": 2,
        "heads": 4, "pad_token_id": pad_id, "eos_token_id": eos_id,
        "tokenizer_version": "celm-byte-bpe-0.3",
        "tokenizer_sha256": EXPECTED_TOKENIZER_SHA256,
        "corpus_record_count": train_audit["record_count"],
        "corpus_character_count": train_audit["character_count"],
        "corpus_sha256": hashlib.sha256("".join(sorted(train_hashes)).encode("ascii")).hexdigest(),
    }
    global_step = 0
    start_epoch = 1
    resume_step = 0
    if os.getenv("CELM_RESUME", "true").lower() == "true" and recovery_checkpoint.is_file():
        saved = torch.load(recovery_checkpoint, map_location="cpu", weights_only=False)
        if saved.get("config") != config:
            raise RuntimeError("Recovery checkpoint configuration/tokenizer does not match this training run.")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        global_step = int(saved["global_step"])
        start_epoch = int(saved["epoch"])
        resume_step = int(saved["step"])
        history = saved.get("history", [])
        if saved.get("torch_rng_state") is not None:
            torch.set_rng_state(saved["torch_rng_state"])
        print(json.dumps({
            "event": "resuming_training",
            "epoch": start_epoch,
            "step": resume_step,
            "global_step": global_step,
        }), flush=True)
    if resume_step >= steps_per_epoch:
        start_epoch += 1
        resume_step = 0
    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        if epoch == start_epoch and resume_step:
            saved = torch.load(recovery_checkpoint, map_location="cpu", weights_only=False)
            loss_sum = float(saved["loss_sum"])
            steps = int(saved["steps"])
            target_tokens = int(saved["target_tokens"])
        else:
            loss_sum = 0.0
            steps = 0
            target_tokens = 0
        for step, (x, y) in enumerate(train_loader, start=1):
            if epoch == start_epoch and step <= resume_step:
                continue
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                ignore_index=IGNORE_ID
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}, step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            global_step += 1
            loss_sum += float(loss.item())
            steps += 1
            target_tokens += int(y.ne(IGNORE_ID).sum().item())
            if step % 50 == 0 or step == 1:
                print(json.dumps({
                    "event": "training_progress", "epoch": epoch, "step": step,
                    "steps_per_epoch": steps_per_epoch, "global_step": global_step,
                    "mean_batch_loss": loss_sum / steps,
                    "target_tokens_seen": target_tokens,
                    "corpus_records": train_audit["record_count"]
                }), flush=True)
            if global_step % 200 == 0:
                save_recovery_checkpoint(
                    recovery_checkpoint, model, optimizer,
                    epoch=epoch, step=step, global_step=global_step,
                    loss_sum=loss_sum, steps=steps, target_tokens=target_tokens,
                    history=history, config=config,
                )
                if os.getenv("CELM_REMOTE_CHECKPOINTS", "true").lower() == "true":
                    persist_remote_checkpoint(client, recovery_checkpoint)

        epoch_report = {
            "epoch": epoch,
            "mean_train_batch_loss": loss_sum / max(steps, 1),
            "training_steps": steps,
            "training_target_tokens": target_tokens,
            "training_metrics": {
                "mean_batch_loss": loss_sum / max(steps, 1),
                "target_tokens": target_tokens,
            },
        }
        history.append(epoch_report)
        save_recovery_checkpoint(
            recovery_checkpoint, model, optimizer,
            epoch=epoch, step=steps_per_epoch, global_step=global_step,
            loss_sum=loss_sum, steps=steps, target_tokens=target_tokens,
            history=history, config=config,
        )
        if os.getenv("CELM_REMOTE_CHECKPOINTS", "true").lower() == "true":
            persist_remote_checkpoint(client, recovery_checkpoint)
        torch.save({
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": {
                "architecture": "CELMTinyGPT", "vocab_size": vocab_size,
                "sequence_length": SEQ_LEN, "width": 128, "layers": 2,
                "heads": 4, "pad_token_id": pad_id, "eos_token_id": eos_id,
                "tokenizer_version": "celm-byte-bpe-0.3",
                "tokenizer_sha256": EXPECTED_TOKENIZER_SHA256,
            },
            "epoch": epoch, "global_step": global_step,
        }, checkpoint)
        print(json.dumps({"event": "epoch_complete", **epoch_report}), flush=True)

    torch.save({
        "state_dict": model.state_dict(),
        "config": {
            "architecture": "CELMTinyGPT",
            "vocab_size": vocab_size,
            "sequence_length": SEQ_LEN,
            "width": 128,
            "layers": 2,
            "heads": 4,
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
            "tokenizer_version": "celm-byte-bpe-0.3",
            "tokenizer_sha256": EXPECTED_TOKENIZER_SHA256,
        },
        "training_seed": SEED,
    }, checkpoint)

    report = {
        "experiment": "CELM first combined-corpus neural-network training run",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "device": str(device),
        "architecture": {"name": "CELMTinyGPT", "width": 128, "layers": 2, "heads": 4},
        "tokenizer": {
            "version": "celm-byte-bpe-0.3",
            "vocabulary_size": vocab_size,
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
            "artifact_source_run_id": "51797432376",
            "artifact_sha256": EXPECTED_TOKENIZER_SHA256,
            "merge_count": 31739,
        },
        "settings": {"sequence_length": SEQ_LEN, "batch_size": BATCH_SIZE, "epochs": EPOCHS, "seed": SEED},
        "training_corpus": train_audit,
        "training_split_composition": original_split_counts,
        "training_windows": len(train_data),
        "supervised_task_targets": task_audit,
        "supervised_task_windows": len(task_data),
        "combined_training_windows": len(combined_data),
        "training_token_count_including_eos": train_data.token_count,
        "checkpoint_interval_steps": 200,
        "epoch_history": history,
        "held_out_evaluation_set_used": False,
        "held_out_evaluation_records_reserved": 101,
        "supabase_data_modified": False,
        "checkpoint": checkpoint.name,
    }
    report["status"] = "completed"
    report["recovery_checkpoint"] = recovery_checkpoint.name
    (OUT / "training-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "result": "success",
        "training_records": train_audit["record_count"],
        "raw_combined_records_before_deduplication": train_audit["raw_record_count"],
        "duplicate_overlap_records_removed": train_audit["duplicate_overlap_count"],
        "training_characters": train_audit["character_count"],
        "training_records_including_former_validation": train_audit["record_count"],
        "training_windows": len(train_data),
        
        "final_training_metrics": history[-1]["training_metrics"],
        "checkpoint": checkpoint.name,
    }, indent=2), flush=True)
    token_cache.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"CELM NEURAL-NETWORK TRAINING FAILED: {exc}", file=sys.stderr, flush=True)
        raise
