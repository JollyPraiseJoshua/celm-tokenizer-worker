#!/usr/bin/env python3
"""CELM v4: robust Q&A parsing and answer-only training with truncation audits."""
from __future__ import annotations
import json, math, os, random, re, sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from supabase import create_client
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("CELM_LM_OUTPUT_DIR", str(ROOT / "lm-output-v4")))
DATASET_ID = "05ed0fa6-6e6f-42ad-80d9-415c87abbc8f"
BUCKET = "celm-tokenizer-artifacts"
TOKENIZER_PATH = "celm-byte-bpe-0.1-dev/ba64d4716f14f401a63b9bf6571317b183df5d50111269af40cfedb7eb027f06/celm-tokenizer.json"
TRAIN_LIMIT = int(os.getenv("CELM_LM_TRAIN_LIMIT", "2048"))
VALID_LIMIT = int(os.getenv("CELM_LM_VALID_LIMIT", "256"))
SEQ_LEN = int(os.getenv("CELM_LM_SEQUENCE_LENGTH", "256"))
EPOCHS = int(os.getenv("CELM_LM_EPOCHS", "5"))
SEED = 20261210
PAD_ID, EOS_ID, IGNORE_ID = 1, 4, -100

def required(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value

def parse_qa(text):
    """Return (question, complete_answer, detected_format); retain any Explanation section."""
    if not isinstance(text, str):
        return None
    raw = text.strip()
    if not raw:
        return None
    # Support the three formats present in the approved corpus.
    patterns = [
        ("question_answer", r"^\s*Question\s*:\s*(.*?)\s*Answer\s*:\s*(.*)$"),
        ("short_qa", r"^\s*Q\s*:\s*(.*?)\s*A\s*:\s*(.*)$"),
        ("instruction_answer", r"^\s*Instruction\s*:\s*(.*?)\s*Answer\s*:\s*(.*)$"),
    ]
    for kind, pattern in patterns:
        match = re.match(pattern, raw, re.I | re.S)
        if not match:
            continue
        question = match.group(1).strip().strip('"“”').strip()
        answer = match.group(2).strip()
        if not question or not answer:
            return None
        # Explanation is part of the desired response, not disposable metadata.
        answer = re.sub(r"\n\s*Explanation\s*:\s*", "\n\nExplanation: ", answer, flags=re.I)
        return question, answer, kind
    return None

def load_records(client):
    rows, offset, page_size = [], 0, 1000
    while True:
        response = (client.schema("celm").from_("training_examples")
            .select("text_content,content_hash,pretraining_split,review_status,quality_status")
            .eq("dataset_id", DATASET_ID).in_("pretraining_split", ["train", "validation"])
            .eq("review_status", "approved").eq("quality_status", "passed")
            .order("id").range(offset, offset + page_size - 1).execute())
        page = response.data or []
        rows.extend(page)
        if len(page) < page_size:
            break
        offset += page_size
    seen, data = set(), {"train": [], "validation": []}
    skipped = {"train": 0, "validation": 0}
    formats = {"train": {}, "validation": {}}
    for row in rows:
        split, digest, raw = row.get("pretraining_split"), row.get("content_hash"), row.get("text_content")
        if split not in data or not isinstance(raw, str) or not raw.strip():
            continue
        if not isinstance(digest, str) or len(digest) != 64:
            raise RuntimeError("Selected record has missing/malformed content hash.")
        key = (split, digest)
        if key in seen:
            continue
        seen.add(key)
        parsed = parse_qa(raw)
        if parsed is None:
            skipped[split] += 1
            continue
        question, answer, kind = parsed
        data[split].append((question, answer))
        formats[split][kind] = formats[split].get(kind, 0) + 1
    if len(data["train"]) < TRAIN_LIMIT or len(data["validation"]) < VALID_LIMIT:
        raise RuntimeError(f"Insufficient parseable Q&A: train={len(data['train'])}, validation={len(data['validation'])}.")
    rng = random.Random(SEED)
    for split in data:
        rng.shuffle(data[split])
    return data["train"][:TRAIN_LIMIT], data["validation"][:VALID_LIMIT], len(rows), skipped, formats

def make_examples(tokenizer, pairs, audit=None):
    """Build next-token targets; record any answer truncation rather than hiding it."""
    audit = audit if audit is not None else {}
    stats = {"examples": 0, "answer_truncated": 0, "answer_tokens_original": 0,
             "answer_tokens_kept": 0, "question_truncated": 0}
    examples = []
    for question, answer in pairs:
        prompt_ids = tokenizer.encode("Question: " + question + "\nAnswer:").ids
        answer_ids = tokenizer.encode(" " + answer).ids
        if not prompt_ids or not answer_ids:
            continue
        if len(prompt_ids) >= SEQ_LEN:
            prompt_ids = prompt_ids[-(SEQ_LEN - 2):]
            stats["question_truncated"] += 1
        room = SEQ_LEN - len(prompt_ids) - 1  # reserve one slot for EOS in ids
        keep = max(1, room - 1)
        stats["answer_tokens_original"] += len(answer_ids)
        if len(answer_ids) > keep:
            stats["answer_truncated"] += 1
            answer_ids = answer_ids[:keep]
        stats["answer_tokens_kept"] += len(answer_ids)
        ids = prompt_ids + answer_ids + [EOS_ID]
        answer_start = len(prompt_ids)
        labels = [IGNORE_ID] * (answer_start - 1) + ids[answer_start:]
        x, y = ids[:-1], labels[:len(ids)-1]
        pad = SEQ_LEN - len(x)
        if pad > 0:
            x += [PAD_ID] * pad
            y += [IGNORE_ID] * pad
        if len(x) != SEQ_LEN or len(y) != SEQ_LEN:
            raise RuntimeError("Bad sequence/label length.")
        if not any(v != IGNORE_ID for v in y):
            continue
        examples.append((torch.tensor(x), torch.tensor(y)))
    stats["examples"] = len(examples)
    stats["answer_token_retention"] = (stats["answer_tokens_kept"] / stats["answer_tokens_original"]
        if stats["answer_tokens_original"] else 1.0)
    audit.update(stats)
    if not examples:
        raise RuntimeError("No usable supervised answer examples.")
    return examples

class Examples(Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

class TinyGPT(nn.Module):
    def __init__(self, vocab_size, seq_len, width=128, layers=2, heads=4):
        super().__init__()
        self.token = nn.Embedding(vocab_size, width, padding_idx=PAD_ID)
        self.position = nn.Embedding(seq_len, width)
        layer = nn.TransformerEncoderLayer(d_model=width, nhead=heads,
            dim_feedforward=width*4, dropout=0.1, batch_first=True,
            norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab_size, bias=False)
        self.head.weight = self.token.weight
        nn.init.normal_(self.token.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position.weight, mean=0.0, std=0.02)
        with torch.no_grad(): self.token.weight[PAD_ID].zero_()
    def forward(self, ids):
        length = ids.size(1)
        causal = torch.triu(torch.ones(length, length, device=ids.device, dtype=torch.bool), diagonal=1)
        padding = ids.eq(PAD_ID)
        x = self.token(ids) + self.position(torch.arange(length, device=ids.device))
        return self.head(self.norm(self.blocks(x, mask=causal, src_key_padding_mask=padding)))

def evaluate(model, loader):
    model.eval(); total, count = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                ignore_index=IGNORE_ID, reduction="sum")
            total += float(loss.item()); count += int(y.ne(IGNORE_ID).sum())
    if not count: raise RuntimeError("No supervised validation answer tokens.")
    return total / count

def generate(model, tokenizer, question):
    model.eval()
    prompt = "Question: " + question + "\nAnswer:"
    ids = tokenizer.encode(prompt).ids[-SEQ_LEN:]
    generated = list(ids)
    with torch.no_grad():
        for _ in range(96):
            context = torch.tensor([generated[-SEQ_LEN:]], dtype=torch.long)
            logits = model(context)[0, -1]
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite generation logits.")
            next_id = int(logits.argmax().item())
            if next_id == EOS_ID:
                break
            generated.append(next_id)
    continuation = generated[len(ids):]
    unique_ratio = len(set(continuation)) / len(continuation) if continuation else 0.0
    return {"answer": tokenizer.decode(continuation), "generated_token_count": len(continuation),
        "unique_token_ratio": unique_ratio, "ended_with_eos": len(continuation) < 96,
        "hit_generation_limit": len(continuation) >= 96}

def main():
    if min(TRAIN_LIMIT, VALID_LIMIT, SEQ_LEN, EPOCHS) < 1:
        raise RuntimeError("Limits must be positive.")
    random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))
    raw = client.storage.from_(BUCKET).download(TOKENIZER_PATH)
    tokenizer_path = OUT / "celm-tokenizer.json"; tokenizer_path.write_bytes(raw)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() != 19474:
        raise RuntimeError("Unexpected tokenizer vocabulary.")
    if tokenizer.token_to_id("<|pad|>") != PAD_ID or tokenizer.token_to_id("<|eos|>") != EOS_ID:
        raise RuntimeError("Special token IDs mismatch.")
    train_pairs, valid_pairs, fetched, skipped, formats = load_records(client)
    train_audit, valid_audit = {}, {}
    train_data = make_examples(tokenizer, train_pairs, train_audit)
    valid_data = make_examples(tokenizer, valid_pairs, valid_audit)
    train_loader = DataLoader(Examples(train_data), batch_size=8, shuffle=True)
    valid_loader = DataLoader(Examples(valid_data), batch_size=8)
    model = TinyGPT(tokenizer.get_vocab_size(), SEQ_LEN)
    initial = evaluate(model, valid_loader)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.05)
    history, best = [], float("inf")
    for epoch in range(EPOCHS):
        model.train(); total, steps = 0.0, 0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=IGNORE_ID)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            total += float(loss.item()); steps += 1
        val = evaluate(model, valid_loader); best = min(best, val)
        entry = {"epoch": epoch+1, "mean_train_batch_loss": total/max(steps,1),
            "validation_answer_loss_per_token": val, "validation_perplexity": math.exp(val) if val < 80 else None,
            "steps": steps}
        history.append(entry); print(json.dumps(entry), flush=True)
    final_train_loss = evaluate(model, DataLoader(Examples(train_data), batch_size=8))
    probes = ["What is a tokenizer?", "Why should raw data be retained before cleaning?",
        "How do you calculate the average speed if a journey covers 180 kilometres in three hours?",
        "Why is binary search unsuitable for an unsorted list?"]
    # Include four real prompts from the training sample to test whether the model
    # can learn even examples it has directly seen; this is a diagnostic, not a
    # claim of generalization or factual correctness.
    memorization_probes = [{"question": q, "reference_answer": a,
        "generation": generate(model, tokenizer, q)} for q, a in train_pairs[:4]]
    generations = [{"question": q, "answer": generate(model, tokenizer, q)} for q in probes]
    torch.save({"state_dict": model.state_dict(), "config": {"architecture":"TinyGPT",
        "vocab_size":tokenizer.get_vocab_size(),"sequence_length":SEQ_LEN,"width":128,"layers":2,
        "heads":4,"pad_token_id":PAD_ID,"eos_token_id":EOS_ID}}, OUT/"celm-tiny-lm.pt")
    report = {"experiment":"CELM answer-only supervised training v4",
        "created_at_utc":datetime.now(timezone.utc).isoformat(),"dataset_id":DATASET_ID,
        "tokenizer_vocab_size":tokenizer.get_vocab_size(),"records_fetched":fetched,
        "sampled_records":{"train":len(train_pairs),"validation":len(valid_pairs)},
        "skipped_unparseable_records":skipped,"parsed_format_counts":formats,
        "sequence_length":SEQ_LEN,"epochs":EPOCHS,"seed":SEED,
        "objective":"Causal next-token loss is masked on Question/prompt tokens; only complete retained Answer tokens and EOS contribute.",
        "prompt_format":"Question: ...\\nAnswer:","initial_validation_answer_loss":initial,
        "final_train_answer_loss":final_train_loss,
        "history":history,"best_validation_answer_loss":best,
        "memorization_probes_on_seen_training_questions":memorization_probes,
        "answer_truncation_audit":{"train":train_audit,"validation":valid_audit},
        "generation_diagnostics":generations,"generation_mode":"eval (dropout disabled)",
        "test_split_read":False,"held_out_101_record_set_read":False,"database_write_performed":False,
        "limitations":["Small CPU experiment; not production-ready.","Validation loss is not a measure of factual correctness.",
            "Answer truncation is measured; long explanations may still be shortened to fit the context window.",
            "The held-out 101-record final test set remains untouched."]}
    (OUT/"lm-v4-report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":"completed","train_examples":len(train_data),"validation_examples":len(valid_data),
        "best_validation_answer_loss":best,"answer_truncation_audit":{"train":train_audit,"validation":valid_audit}}),flush=True)

if __name__ == "__main__":
    try: main()
    except Exception as exc:
        print(f"CELM V4 TRAINING FAILED: {exc}",file=sys.stderr); raise
