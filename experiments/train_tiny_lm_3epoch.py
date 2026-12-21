# Trigger the dedicated three-epoch comparison workflow on this commit.
#!/usr/bin/env python3
"""Small, isolated CELM next-token LM experiment. Reads Supabase; writes only local artifacts."""
from __future__ import annotations
import json, math, os, random, sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from supabase import create_client
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("CELM_LM_OUTPUT_DIR", str(ROOT / "lm-3epoch-output")))
TRAIN_TABLE = "tokenizer_training_snapshot_v1"
VALID_TABLE = "tokenizer_validation_snapshot_v1"
EXPECTED_TRAIN_RECORDS = 87273
EXPECTED_VALID_RECORDS = 3741
TOKENIZER_VERSION = "celm-byte-bpe-0.3"
BUCKET = "celm-tokenizer-artifacts"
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
    rows = (client.schema("celm").from_("tokenizer_versions")
        .select("tokenizer_version,status,vocab_size,metadata")
        .eq("tokenizer_version", TOKENIZER_VERSION).limit(1).execute().data or [])
    if len(rows) != 1 or rows[0]["status"] != "ready":
        raise RuntimeError(f"Tokenizer {TOKENIZER_VERSION} is not registered as ready.")
    metadata = rows[0].get("metadata") or {}
    path = metadata.get("tokenizer_storage_path")
    expected_sha = metadata.get("tokenizer_sha256")
    expected_vocab = int(rows[0]["vocab_size"])
    special_ids = metadata.get("special_token_ids") or {}
    if not path or not expected_sha:
        raise RuntimeError("Tokenizer registry is missing its artifact path or SHA-256.")
    raw = client.storage.from_(BUCKET).download(path)
    import hashlib
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise RuntimeError("Downloaded tokenizer SHA-256 does not match its registry.")
    local = OUT / "celm-tokenizer.json"
    OUT.mkdir(parents=True, exist_ok=True)
    local.write_bytes(raw)
    tokenizer = Tokenizer.from_file(str(local))
    if tokenizer.get_vocab_size() != expected_vocab or expected_vocab != 32000:
        raise RuntimeError(f"Tokenizer vocabulary mismatch: expected 32000, got {tokenizer.get_vocab_size()}.")
    required_ids = {"<|endoftext|>": 0, "<|pad|>": PAD_ID, "<|unk|>": 2, "<|bos|>": 3, "<|eos|>": EOS_ID}
    for token, expected in required_ids.items():
        actual = tokenizer.token_to_id(token)
        if actual != expected or special_ids.get(token) != expected:
            raise RuntimeError(f"Unexpected {token} token ID: {actual}; registry says {special_ids.get(token)}.")
    return tokenizer

def load_snapshot(client, table_name, expected_count):
    rows, offset, page_size = [], 0, 1000
    while True:
        response = (client.schema("celm").from_(table_name)
            .select("text_content,content_hash,char_count")
            .order("content_hash").range(offset, offset + page_size - 1).execute())
        page = response.data or []
        rows.extend(page)
        if len(page) < page_size:
            break
        offset += page_size
    if len(rows) != expected_count:
        raise RuntimeError(
            f"{table_name} record count changed: expected {expected_count}, found {len(rows)}."
        )
    seen = set()
    texts = []
    for row in rows:
        digest, text = row.get("content_hash"), row.get("text_content")
        if not isinstance(digest, str) or len(digest) != 64:
            raise RuntimeError(f"{table_name} contains a malformed content hash.")
        if digest in seen:
            raise RuntimeError(f"{table_name} contains duplicate content hashes.")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(f"{table_name} contains empty text.")
        if int(row.get("char_count") or -1) != len(text):
            raise RuntimeError(f"{table_name} contains an incorrect character count.")
        seen.add(digest)
        texts.append(text)
    return texts

def load_records(client):
    train = load_snapshot(client, TRAIN_TABLE, EXPECTED_TRAIN_RECORDS)
    validation = load_snapshot(client, VALID_TABLE, EXPECTED_VALID_RECORDS)
    train_texts = set(train)
    original_validation_count = len(validation)
    # Keep the full training corpus intact. Remove exact train/validation
    # duplicates from validation at load time so validation remains independent.
    validation = [text for text in validation if text not in train_texts]
    overlap_count = original_validation_count - len(validation)
    if not validation:
        raise RuntimeError("No independent validation records remain after overlap filtering.")
    split_stats = {
        "train_records_loaded": len(train),
        "validation_records_loaded": original_validation_count,
        "train_validation_overlap_removed": overlap_count,
        "validation_records_retained": len(validation)
    }
    print(json.dumps({"split_integrity": split_stats}), flush=True)
    return train, validation, split_stats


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
        # Small GPT-style embeddings keep tied output logits well-scaled.
        nn.init.normal_(self.token.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token.weight[PAD_ID].zero_()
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

def generate_sample(model, tokenizer, prompt, max_new_tokens=64):
    model.eval()
    ids = tokenizer.encode(prompt).ids
    if not ids:
        raise RuntimeError("Generation prompt tokenized to an empty sequence.")
    prompt_context = list(ids[-SEQ_LEN:])
    generated = list(prompt_context)
    ended_with_eos = False
    with torch.no_grad():
        for _ in range(max_new_tokens):
            context = torch.tensor([generated[-SEQ_LEN:]], dtype=torch.long)
            logits = model(context)[0, -1]
            if not torch.isfinite(logits).all():
                raise RuntimeError("Generation produced non-finite logits.")
            next_id = int(torch.argmax(logits).item())
            if next_id == EOS_ID:
                ended_with_eos = True
                break
            generated.append(next_id)
    continuation_ids = generated[len(prompt_context):]
    continuation = tokenizer.decode(continuation_ids)
    unique_ratio = (len(set(continuation_ids)) / len(continuation_ids)
                    if continuation_ids else 0.0)
    return {
        "generated_continuation": continuation,
        "generated_token_count": len(continuation_ids),
        "unique_token_ratio": unique_ratio,
        "ended_with_eos": ended_with_eos,
        "hit_generation_limit": len(continuation_ids) >= max_new_tokens
    }

def main():
    if min(SEQ_LEN, EPOCHS) < 1:
        raise RuntimeError("Sequence length and epochs must be positive.")
    random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(2)
    device = torch.device("cpu")
    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))
    tokenizer = load_tokenizer(client)
    train_texts, valid_texts, split_stats = load_records(client)
    train_blocks = encode_blocks(tokenizer, train_texts)
    valid_blocks = encode_blocks(tokenizer, valid_texts)
    train_loader = DataLoader(Blocks(train_blocks), batch_size=16, shuffle=True)
    valid_loader = DataLoader(Blocks(valid_blocks), batch_size=16)
    model = TinyGPT(tokenizer.get_vocab_size(), SEQ_LEN).to(device)
    model.eval()
    with torch.no_grad():
        probe = next(iter(valid_loader))[0][:2].to(device)
        initial_logits = model(probe)
        if not torch.isfinite(initial_logits).all():
            raise RuntimeError("Initial model logits are non-finite.")
        initial_logit_abs_max = float(initial_logits.abs().max().item())
    initial_validation_loss = evaluate(model, valid_loader, device)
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
                        "validation_perplexity": math.exp(val_loss) if val_loss < 80 else None,
                        "steps": steps})
        print(json.dumps(history[-1]), flush=True)
        # Preserve an isolated checkpoint at every epoch for direct comparison.
        epoch_config = {
            "architecture": "TinyGPT", "vocab_size": tokenizer.get_vocab_size(),
            "sequence_length": SEQ_LEN, "width": 128, "layers": 2, "heads": 4,
            "pad_token_id": PAD_ID, "eos_token_id": EOS_ID
        }
        torch.save({
            "state_dict": model.state_dict(), "config": epoch_config,
            "epoch": epoch, "experiment": "CELM controlled three-epoch full-corpus comparison"
        }, OUT / f"celm-tiny-lm-epoch-{epoch}.pt")
    OUT.mkdir(parents=True, exist_ok=True)
    # Fixed diagnostic prompts span several simple task types. These are
    # qualitative probes, not a held-out benchmark or automatic correctness score.
    evaluation_prompts = [
        {"category": "definition", "prompt": "Question: What is a tokenizer?\nAnswer:"},
        {"category": "explanation", "prompt": "Question: Why do people use computers?\nAnswer:"},
        {"category": "list_instruction", "prompt": "Question: Give two benefits of reading books.\nAnswer:"},
        {"category": "science", "prompt": "Question: What is photosynthesis?\nAnswer:"},
        {"category": "basic_math", "prompt": "Question: How do you find the area of a rectangle?\nAnswer:"},
        {"category": "coding", "prompt": "Question: Write a simple Python function that adds two numbers.\nAnswer:"},
        {"category": "grammar", "prompt": "Question: Correct this sentence: She go to school every day.\nAnswer:"},
        {"category": "instruction", "prompt": "Question: Explain the word 'honest' in one short sentence.\nAnswer:"}
    ]
    generation_results = []
    for item in evaluation_prompts:
        result = generate_sample(model, tokenizer, item["prompt"])
        generation_results.append({
            "category": item["category"],
            "prompt": item["prompt"],
            **result
        })
    torch.save({"state_dict": model.state_dict(), "config": {
        "architecture": "TinyGPT", "vocab_size": tokenizer.get_vocab_size(),
        "sequence_length": SEQ_LEN, "width": 128, "layers": 2, "heads": 4,
        "pad_token_id": PAD_ID, "eos_token_id": EOS_ID}}, OUT / "celm-tiny-lm.pt")
    report = {
        "experiment": "CELM controlled three-epoch full-corpus next-token language-model experiment",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_snapshot": TRAIN_TABLE, "validation_snapshot": VALID_TABLE,
        "tokenizer_version": TOKENIZER_VERSION, "tokenizer_vocab_size": tokenizer.get_vocab_size(),
        "records_fetched_from_verified_snapshots": {"train": len(train_texts), "validation": split_stats["validation_records_loaded"]},
        "split_integrity": split_stats,
        "unique_sample_records": {"train": len(train_texts), "validation": len(valid_texts)},
        "token_blocks": {"train": len(train_blocks), "validation": len(valid_blocks)},
        "sequence_length": SEQ_LEN, "epochs": EPOCHS, "seed": SEED,
        "initial_validation_loss": initial_validation_loss,
        "initial_logits_absolute_max": initial_logit_abs_max,
        "history": history, "best_validation_loss": best_loss,
        "generation_diagnostic_suite": {
            "decoding": "greedy",
            "max_new_tokens_per_prompt": 64,
            "prompt_count": len(generation_results),
            "results": generation_results,
            "note": "Qualitative diagnostic probes only. Outputs are not automatically graded and do not establish factual accuracy, reasoning, or instruction-following ability."
        },
        "held_out_evaluation_set_used": False, "test_split_read": False,
        "database_write_performed": False, "model_weights_persisted_to_database": False,
        "limitations": [
            "Full-corpus first training run on a small CPU model; not a production CELM model.",
            "Validation loss measures next-token prediction, not factual accuracy or instruction-following quality.",
            "No held-out test examples were read; do not use this result as final model evaluation.",
            "This isolated experiment trains for three full-corpus epochs and saves a checkpoint after each epoch for comparison."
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
