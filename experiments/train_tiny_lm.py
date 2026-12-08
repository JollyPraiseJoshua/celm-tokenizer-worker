#!/usr/bin/env python3
"""Small, isolated CELM next-token LM experiment. Reads Supabase; writes only local artifacts."""
from __future__ import annotations
import hashlib, json, math, os, random, sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from supabase import create_client
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("CELM_LM_OUTPUT_DIR", str(ROOT / "lm-output")))
DATASET_ID = "05ed0fa6-6e6f-42ad-80d9-415c87abbc8f"
TOKENIZER_VERSION = "celm-byte-bpe-0.1-dev"
BUCKET = "celm-tokenizer-artifacts"
TOKENIZER_PATH = "celm-byte-bpe-0.1-dev/ba64d4716f14f401a63b9bf6571317b183df5d50111269af40cfedb7eb027f06/celm-tokenizer.json"
TRAIN_LIMIT = int(os.getenv("CELM_LM_TRAIN_LIMIT", "512"))
VALID_LIMIT = int(os.getenv("CELM_LM_VALID_LIMIT", "64"))
SEQ_LEN = int(os.getenv("CELM_LM_SEQUENCE_LENGTH", "128"))
EPOCHS = int(os.getenv("CELM_LM_EPOCHS", "2"))
SEED = 20261208
PAD_ID, EOS_ID = 1, 4

def required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value

def load_tokenizer(client) -> Tokenizer:
    raw = client.storage.from_(BUCKET).download(TOKENIZER_PATH)
    local = OUT / "celm-tokenizer.json"
    OUT.mkdir(parents=True, exist_ok=True)
    local.write_bytes(raw)
    tokenizer = Tokenizer.from_file(str(local))
    if tokenizer.get_vocab_size() != 19474:
        raise RuntimeError(f"Unexpected tokenizer vocabulary size: {tokenizer.get_vocab_size()}")
    for token, expected in (("<|pad|>", PAD_ID), ("<|eos|>", EOS_ID)):
        if tokenizer.token_to_id(token) != expected:
            raise RuntimeError(f"Unexpected {token} token ID")
    return tokenizer

def load_records(client):
    rows, offset, page_size = [], 0, 1000
    while True:
        response = (client.schema("celm").from_("training_examples")
            .select("text_content,content_hash,pretraining_split,review_status,quality_status")
            .eq("dataset_id", DATASET_ID)
            .in_("pretraining_split", ["train", "validation"])
            .eq("review_status", "approved").eq("quality_status", "passed")
            .order("id").range(offset, offset + page_size - 1).execute())
        page = response.data or []
        rows.extend(page)
        if len(page) < page_size:
            break
        offset += page_size
    # Deduplicate by the already stored content hash. Keep splits separate.
    seen = set()
    unique = {"train": [], "validation": []}
    for row in rows:
        split, digest, text = row.get("pretraining_split"), row.get("content_hash"), row.get("text_content")
        if split not in unique or not isinstance(text, str) or not text.strip():
            continue
        if not isinstance(digest, str) or len(digest) != 64:
            raise RuntimeError("A selected record has a missing or malformed content hash.")
        actual = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if actual != digest:
            raise RuntimeError("A selected record failed its stored SHA-256 check.")
        key = (split, digest)
        if key in seen:
            continue
        seen.add(key)
        unique[split].append(text)
    if len(unique["train"]) < TRAIN_LIMIT or len(unique["validation"]) < VALID_LIMIT:
        raise RuntimeError("Not enough unique approved records for the requested pilot sample.")
    rng = random.Random(SEED)
    rng.shuffle(unique["train"])
    rng.shuffle(unique["validation"])
    return unique["train"][:TRAIN_LIMIT], unique["validation"][:VALID_LIMIT], len(rows)

def encode_blocks(tokenizer, texts):
    blocks = []
    for text in texts:
        ids = tokenizer.encode(text).ids + [EOS_ID]
        # Keep short records; split longer records into fixed-size next-token blocks.
        for start in range(0, len(ids) - 1, SEQ_LEN):
            chunk = ids[start:start + SEQ_LEN + 1]
            if len(chunk) < 2:
                continue
            if len(chunk) < SEQ_LEN + 1:
                chunk += [PAD_ID] * (SEQ_LEN + 1 - len(chunk))
            blocks.append(torch.tensor(chunk, dtype=torch.long))
    if not blocks:
        raise RuntimeError("Tokenization produced no usable training blocks.")
    return blocks

class Blocks(Dataset):
    def __init__(self, blocks): self.blocks = blocks
    def __len__(self): return len(self.blocks)
    def __getitem__(self, i):
        x = self.blocks[i]
        return x[:-1], x[1:]

class TinyGPT(nn.Module):
    def __init__(self, vocab_size, seq_len, width=128, layers=2, heads=4):
        super().__init__()
        self.token = nn.Embedding(vocab_size, width, padding_idx=PAD_ID)
        self.position = nn.Embedding(seq_len, width)
        layer = nn.TransformerEncoderLayer(d_model=width, nhead=heads,
            dim_feedforward=width * 4, dropout=0.1, batch_first=True,
            norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, num_layers=layers,
            enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab_size, bias=False)
        self.head.weight = self.token.weight
        self.seq_len = seq_len
    def forward(self, ids):
        length = ids.size(1)
        causal = torch.triu(torch.ones(length, length, device=ids.device, dtype=torch.bool), diagonal=1)
        padding = ids.eq(PAD_ID)
        x = self.token(ids) + self.position(torch.arange(length, device=ids.device))
        x = self.blocks(x, mask=causal, src_key_padding_mask=padding)
        return self.head(self.norm(x))

def evaluate(model, loader, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="sum")
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            count = int(y.ne(PAD_ID).sum().item())
            total_loss += float(loss.item())
            total_tokens += count
    if not total_tokens:
        raise RuntimeError("Validation produced zero non-padding tokens.")
    return total_loss / total_tokens

def main():
    if min(TRAIN_LIMIT, VALID_LIMIT, SEQ_LEN, EPOCHS) < 1:
        raise RuntimeError("Pilot limits, sequence length, and epochs must be positive.")
    random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(2)
    device = torch.device("cpu")
    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))
    tokenizer = load_tokenizer(client)
    train_texts, valid_texts, fetched_count = load_records(client)
    train_blocks = encode_blocks(tokenizer, train_texts)
    valid_blocks = encode_blocks(tokenizer, valid_texts)
    train_loader = DataLoader(Blocks(train_blocks), batch_size=8, shuffle=True)
    valid_loader = DataLoader(Blocks(valid_blocks), batch_size=8)
    model = TinyGPT(tokenizer.get_vocab_size(), SEQ_LEN).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    history, best_loss = [], float("inf")
    for epoch in range(EPOCHS):
        model.train()
        running, steps = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                y.reshape(-1), ignore_index=PAD_ID)
            if not torch.isfinite(loss):
                raise RuntimeError("Training loss became non-finite.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.item()); steps += 1
        val_loss = evaluate(model, valid_loader, device)
        best_loss = min(best_loss, val_loss)
        history.append({"epoch": epoch + 1, "mean_train_batch_loss": running / max(steps, 1),
                        "validation_loss_per_token": val_loss,
                        "validation_perplexity": math.exp(min(val_loss, 20.0)),
                        "steps": steps})
        print(json.dumps(history[-1]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": {
        "architecture": "TinyGPT", "vocab_size": tokenizer.get_vocab_size(),
        "sequence_length": SEQ_LEN, "width": 128, "layers": 2, "heads": 4,
        "pad_token_id": PAD_ID, "eos_token_id": EOS_ID}}, OUT / "celm-tiny-lm.pt")
    report = {
        "experiment": "CELM tiny next-token language-model pilot",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": DATASET_ID, "dataset_name": "CELM Question Answer and Instruction Pilot v0.1",
        "tokenizer_version": TOKENIZER_VERSION, "tokenizer_vocab_size": tokenizer.get_vocab_size(),
        "records_fetched_from_approved_splits": fetched_count,
        "unique_sample_records": {"train": len(train_texts), "validation": len(valid_texts)},
        "token_blocks": {"train": len(train_blocks), "validation": len(valid_blocks)},
        "sequence_length": SEQ_LEN, "epochs": EPOCHS, "seed": SEED,
        "history": history, "best_validation_loss": best_loss,
        "held_out_evaluation_set_used": False, "test_split_read": False,
        "database_write_performed": False, "model_weights_persisted_to_database": False,
        "limitations": [
            "Small CPU pilot only; not a production CELM model.",
            "Validation loss measures next-token prediction, not factual accuracy or instruction-following quality.",
            "No held-out test examples were read; do not use this result as final model evaluation."
        ]
    }
    (OUT / "lm-pilot-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "completed", "best_validation_loss": best_loss,
                      "train_blocks": len(train_blocks), "validation_blocks": len(valid_blocks)}))

if __name__ == "__main__":
    try: main()
    except Exception as exc:
        print(f"LM PILOT FAILED: {exc}", file=sys.stderr)
        raise
