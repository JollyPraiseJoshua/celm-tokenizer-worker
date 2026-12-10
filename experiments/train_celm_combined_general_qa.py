#!/usr/bin/env python3
"""CELM combined learning pilot: general-text pretraining followed by Q&A fine-tuning.

Reads approved train/validation rows only. It never reads the protected 101-record test
dataset and never writes to Supabase. The 240 literary/paratext records flagged as
pending in the general corpus rights register are deliberately excluded.
"""
from __future__ import annotations
import json, math, os, random, re, sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from supabase import create_client
from tokenizers import Tokenizer

from train_answer_only_v3 import TinyGPT, PAD_ID, EOS_ID, IGNORE_ID, parse_qa, required

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("CELM_COMBINED_OUTPUT_DIR", str(ROOT / "combined-learning-output")))
BUCKET = "celm-tokenizer-artifacts"
TOKENIZER_PATH = "celm-byte-bpe-0.1-dev/ba64d4716f14f401a63b9bf6571317b183df5d50111269af40cfedb7eb027f06/celm-tokenizer.json"
GENERAL_DATASET_ID = "13df9c14-bcde-455d-a417-8018031a5f18"
QA_DATASET_ID = "05ed0fa6-6e6f-42ad-80d9-415c87abbc8f"
HELDOUT_TEST_DATASET_ID = "0179ee44-8de2-43c5-ba7a-9e3250e7fa5d"
SEQ_LEN = 256
BATCH_SIZE = 16
QA_TRAIN_LIMIT = 8192
GENERAL_EPOCHS = 2
QA_EPOCHS = 3
SEED = 20261210
EXCLUDED_GENERAL_TYPES = {
    "literature_prose", "authorial_paratext", "authorial_poetry", "editorial_endnotes"
}

class TensorPairs(Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, index): return self.items[index]

def fetch_split(client, dataset_id, split):
    rows, offset, page_size = [], 0, 1000
    while True:
        response = (client.schema("celm").from_("training_examples")
            .select("id,text_content,content_hash,pretraining_split,review_status,quality_status,content_type,source_label")
            .eq("dataset_id", dataset_id)
            .eq("pretraining_split", split)
            .eq("review_status", "approved")
            .eq("quality_status", "passed")
            .order("id").range(offset, offset + page_size - 1).execute())
        page = response.data or []
        rows.extend(page)
        if len(page) < page_size: break
        offset += page_size
    return rows

def fetch_dataset(client, dataset_id):
    return fetch_split(client, dataset_id, "train"), fetch_split(client, dataset_id, "validation")

def deduplicate(rows):
    seen, output = set(), []
    for row in rows:
        digest = row.get("content_hash")
        if not isinstance(digest, str) or len(digest) != 64:
            raise RuntimeError("A selected row has a missing or malformed content hash.")
        if digest in seen: continue
        seen.add(digest)
        output.append(row)
    return output

def general_rows(rows):
    kept, excluded, skipped = [], 0, 0
    for row in deduplicate(rows):
        text = row.get("text_content")
        if not isinstance(text, str) or not text.strip():
            skipped += 1
            continue
        if row.get("content_type") in EXCLUDED_GENERAL_TYPES:
            excluded += 1
            continue
        kept.append(text.strip())
    return kept, {"excluded_pending_rights_or_quality_types": excluded, "empty_records": skipped}

def qa_pairs(rows):
    pairs, skipped = [], 0
    for row in deduplicate(rows):
        parsed = parse_qa(row.get("text_content"))
        if parsed is None:
            skipped += 1
            continue
        question, answer, _kind = parsed
        pairs.append((question, answer))
    return pairs, skipped

def general_windows(tokenizer, documents):
    """Causal next-token windows over general prose; EOS separates documents."""
    examples = []
    token_total = 0
    for document in documents:
        ids = tokenizer.encode(document).ids + [EOS_ID]
        token_total += len(ids)
        start = 0
        while start < len(ids) - 1:
            chunk = ids[start:start + SEQ_LEN + 1]
            if len(chunk) < 2: break
            x, y = chunk[:-1], chunk[1:]
            pad = SEQ_LEN - len(x)
            if pad > 0:
                x += [PAD_ID] * pad
                y += [IGNORE_ID] * pad
            examples.append((torch.tensor(x, dtype=torch.long),
                             torch.tensor(y, dtype=torch.long)))
            if len(chunk) < SEQ_LEN + 1: break
            start += SEQ_LEN
    if not examples: raise RuntimeError("No general-language token windows were created.")
    return examples, token_total

def qa_windows(tokenizer, pairs):
    examples, stats = [], {
        "examples": 0, "answer_truncated": 0, "question_truncated": 0,
        "answer_tokens_original": 0, "answer_tokens_kept": 0
    }
    for question, answer in pairs:
        prompt_ids = tokenizer.encode("Question: " + question + "\nAnswer:").ids
        answer_ids = tokenizer.encode(" " + answer).ids
        if not prompt_ids or not answer_ids: continue
        if len(prompt_ids) >= SEQ_LEN:
            prompt_ids = prompt_ids[-(SEQ_LEN - 2):]
            stats["question_truncated"] += 1
        room = SEQ_LEN - len(prompt_ids) - 1
        keep = max(1, room - 1)
        stats["answer_tokens_original"] += len(answer_ids)
        if len(answer_ids) > keep:
            answer_ids = answer_ids[:keep]
            stats["answer_truncated"] += 1
        stats["answer_tokens_kept"] += len(answer_ids)
        ids = prompt_ids + answer_ids + [EOS_ID]
        labels = [IGNORE_ID] * (len(prompt_ids) - 1) + ids[len(prompt_ids):]
        x, y = ids[:-1], labels[:len(ids)-1]
        pad = SEQ_LEN - len(x)
        if pad > 0:
            x += [PAD_ID] * pad
            y += [IGNORE_ID] * pad
        examples.append((torch.tensor(x, dtype=torch.long),
                         torch.tensor(y, dtype=torch.long)))
    stats["examples"] = len(examples)
    stats["answer_token_retention"] = (
        stats["answer_tokens_kept"] / stats["answer_tokens_original"]
        if stats["answer_tokens_original"] else 1.0
    )
    if not examples: raise RuntimeError("No parseable Q&A examples.")
    return examples, stats

def evaluate(model, loader):
    model.eval()
    total_loss, token_count = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                ignore_index=IGNORE_ID, reduction="sum")
            total_loss += float(loss.item())
            token_count += int(y.ne(IGNORE_ID).sum())
    if token_count == 0: raise RuntimeError("Validation contains no target tokens.")
    mean_loss = total_loss / token_count
    return {"loss_per_token": mean_loss,
            "perplexity": math.exp(mean_loss) if mean_loss < 80 else None,
            "target_tokens": token_count}

def train_epoch(model, loader, optimizer, stage, epoch):
    model.train()
    total, steps, tokens = 0.0, 0, 0
    for x, y in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1),
            ignore_index=IGNORE_ID)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite {stage} loss in epoch {epoch}.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += float(loss.item())
        steps += 1
        tokens += int(y.ne(IGNORE_ID).sum())
    return {"mean_batch_loss": total / max(steps, 1), "steps": steps, "target_tokens": tokens}

def generate(model, tokenizer, question, reference=None):
    model.eval()
    prompt = "Question: " + question + "\nAnswer:"
    prompt_ids = tokenizer.encode(prompt).ids[-SEQ_LEN:]
    generated = list(prompt_ids)
    ended = False
    with torch.no_grad():
        for _ in range(96):
            context = torch.tensor([generated[-SEQ_LEN:]], dtype=torch.long)
            logits = model(context)[0, -1]
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite logits during generation.")
            next_id = int(logits.argmax().item())
            if next_id == EOS_ID:
                ended = True
                break
            generated.append(next_id)
    continuation = generated[len(prompt_ids):]
    answer = tokenizer.decode(continuation).strip()
    tokens = re.findall(r"[a-z0-9]+", answer.lower())
    result = {
        "question": question, "generated_answer": answer,
        "generated_tokens": len(continuation), "ended_with_eos": ended,
        "unique_token_ratio": len(set(continuation)) / max(1, len(continuation))
    }
    if reference is not None:
        ref_tokens = re.findall(r"[a-z0-9]+", reference.lower())
        overlap = len(set(tokens) & set(ref_tokens))
        precision = overlap / max(1, len(set(tokens)))
        recall = overlap / max(1, len(set(ref_tokens)))
        result["reference_answer"] = reference
        result["reference_token_overlap_f1"] = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
    return result

def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)

    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))
    raw_tokenizer = client.storage.from_(BUCKET).download(TOKENIZER_PATH)
    tokenizer_path = OUT / "celm-tokenizer.json"
    tokenizer_path.write_bytes(raw_tokenizer)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() != 19474:
        raise RuntimeError("Unexpected persisted tokenizer vocabulary size.")
    if tokenizer.token_to_id("<|pad|>") != PAD_ID or tokenizer.token_to_id("<|eos|>") != EOS_ID:
        raise RuntimeError("Persisted tokenizer special-token IDs do not match training code.")

    general_train_rows, general_val_rows = fetch_dataset(client, GENERAL_DATASET_ID)
    qa_train_rows, qa_val_rows = fetch_dataset(client, QA_DATASET_ID)

    general_train_text, general_train_audit = general_rows(general_train_rows)
    general_val_text, general_val_audit = general_rows(general_val_rows)
    qa_train, qa_train_skipped = qa_pairs(qa_train_rows)
    qa_val, qa_val_skipped = qa_pairs(qa_val_rows)

    rng = random.Random(SEED)
    rng.shuffle(qa_train)
    if len(qa_train) < QA_TRAIN_LIMIT:
        raise RuntimeError(f"Need {QA_TRAIN_LIMIT} parseable Q&A train records; found {len(qa_train)}.")
    qa_train = qa_train[:QA_TRAIN_LIMIT]
    if len(qa_val) < 500:
        raise RuntimeError(f"Expected at least 500 Q&A validation records; found {len(qa_val)}.")

    general_train, general_train_tokens = general_windows(tokenizer, general_train_text)
    general_val, general_val_tokens = general_windows(tokenizer, general_val_text)
    qa_train_data, qa_train_audit = qa_windows(tokenizer, qa_train)
    qa_val_data, qa_val_audit = qa_windows(tokenizer, qa_val)

    general_train_loader = DataLoader(TensorPairs(general_train), batch_size=BATCH_SIZE, shuffle=True)
    general_val_loader = DataLoader(TensorPairs(general_val), batch_size=BATCH_SIZE)
    qa_train_loader = DataLoader(TensorPairs(qa_train_data), batch_size=BATCH_SIZE, shuffle=True)
    qa_val_loader = DataLoader(TensorPairs(qa_val_data), batch_size=BATCH_SIZE)

    model = TinyGPT(tokenizer.get_vocab_size(), SEQ_LEN, width=128, layers=2, heads=4)
    initial_general_val = evaluate(model, general_val_loader)
    initial_qa_val = evaluate(model, qa_val_loader)

    general_optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.05)
    general_history = []
    for epoch in range(1, GENERAL_EPOCHS + 1):
        train_stats = train_epoch(model, general_train_loader, general_optimizer, "general", epoch)
        val_stats = evaluate(model, general_val_loader)
        entry = {"epoch": epoch, "train": train_stats, "validation": val_stats}
        general_history.append(entry)
        print(json.dumps({"stage": "general_pretraining", **entry}), flush=True)

    after_general_qa_val = evaluate(model, qa_val_loader)
    qa_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    qa_history, best_qa_loss = [], float("inf")
    best_path = OUT / "celm-combined-best.pt"
    for epoch in range(1, QA_EPOCHS + 1):
        train_stats = train_epoch(model, qa_train_loader, qa_optimizer, "qa", epoch)
        qa_val_stats = evaluate(model, qa_val_loader)
        general_val_stats = evaluate(model, general_val_loader)
        entry = {"epoch": epoch, "train": train_stats,
                 "qa_validation": qa_val_stats, "general_validation": general_val_stats}
        qa_history.append(entry)
        print(json.dumps({"stage": "qa_finetuning", **entry}), flush=True)
        if qa_val_stats["loss_per_token"] < best_qa_loss:
            best_qa_loss = qa_val_stats["loss_per_token"]
            torch.save({"state_dict": model.state_dict(),
                "config": {"architecture":"TinyGPT","vocab_size":tokenizer.get_vocab_size(),
                    "sequence_length":SEQ_LEN,"width":128,"layers":2,"heads":4,
                    "pad_token_id":PAD_ID,"eos_token_id":EOS_ID}}, best_path)

    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])

    probe_rng = random.Random(SEED + 1)
    probes = list(qa_val)
    probe_rng.shuffle(probes)
    selected_probes = probes[:24]
    generations = [generate(model, tokenizer, q, a) for q, a in selected_probes]

    final_general_val = evaluate(model, general_val_loader)
    final_qa_val = evaluate(model, qa_val_loader)
    report = {
        "experiment": "CELM combined general-language pretraining plus Q&A fine-tuning pilot",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "architecture": {"name":"TinyGPT","width":128,"layers":2,"heads":4},
        "tokenizer_vocab_size": tokenizer.get_vocab_size(),
        "sequence_length": SEQ_LEN, "batch_size": BATCH_SIZE,
        "general_dataset_id": GENERAL_DATASET_ID, "qa_dataset_id": QA_DATASET_ID,
        "protected_test_dataset_id": HELDOUT_TEST_DATASET_ID,
        "source_rows_read": {
            "general_train_rows": len(general_train_rows),
            "general_validation_rows": len(general_val_rows),
            "qa_train_rows": len(qa_train_rows),
            "qa_validation_rows": len(qa_val_rows)
        },
        "selected_training_data": {
            "general_train_documents": len(general_train_text),
            "general_train_token_windows": len(general_train),
            "general_train_tokens_before_windowing": general_train_tokens,
            "general_validation_documents": len(general_val_text),
            "general_validation_token_windows": len(general_val),
            "general_validation_tokens_before_windowing": general_val_tokens,
            "qa_train_records_used": len(qa_train),
            "qa_train_examples": len(qa_train_data),
            "qa_validation_records_used": len(qa_val),
            "qa_validation_examples": len(qa_val_data)
        },
        "general_corpus_filter": {
            "excluded_content_types": sorted(EXCLUDED_GENERAL_TYPES),
            "train": general_train_audit, "validation": general_val_audit,
            "reason": "The corpus rights register flags 240 literary/paratext records as pending; these are not used in this pilot."
        },
        "parse_skips": {"qa_train": qa_train_skipped, "qa_validation": qa_val_skipped},
        "answer_truncation_audit": {"train": qa_train_audit, "validation": qa_val_audit},
        "training": {
            "general_pretraining_epochs": GENERAL_EPOCHS,
            "qa_finetuning_epochs": QA_EPOCHS,
            "general_history": general_history, "qa_history": qa_history,
            "initial_general_validation": initial_general_val,
            "initial_qa_validation": initial_qa_val,
            "qa_validation_after_general_pretraining": after_general_qa_val,
            "final_best_checkpoint_general_validation": final_general_val,
            "final_best_checkpoint_qa_validation": final_qa_val,
            "best_qa_validation_loss": best_qa_loss,
            "checkpoint_selection": "Lowest Q&A validation loss across Q&A fine-tuning epochs."
        },
        "unseen_validation_generations": generations,
        "data_safety": {
            "general_train_and_validation_only": True,
            "qa_train_and_validation_only": True,
            "held_out_101_record_test_set_read": False,
            "held_out_101_record_test_set_used_for_training": False,
            "supabase_database_written": False,
            "supabase_rows_modified": False,
            "tokenizer_storage_read": True
        },
        "limitations": [
            "This is a small CPU pilot, not a ChatGPT-scale model.",
            "Validation loss and token overlap do not prove factual accuracy or robust reasoning.",
            "Generated validation answers must be reviewed for relevance, correctness, explanation quality and topic coverage.",
            "The protected 101-record final test set remains untouched.",
            "The 240 pending literary/paratext records were excluded pending source and quality reconciliation."
        ]
    }
    torch.save(checkpoint, OUT / "celm-combined-best-checkpoint.pt")
    (OUT / "celm-combined-learning-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status":"completed",
        "general_documents":len(general_train_text),
        "general_windows":len(general_train),
        "qa_train_records":len(qa_train),
        "qa_validation_records":len(qa_val),
        "best_qa_validation_loss":best_qa_loss,
        "final_general_validation_loss":final_general_val["loss_per_token"],
        "final_qa_validation_loss":final_qa_val["loss_per_token"],
        "unseen_validation_generations":len(generations)
    }), flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"CELM COMBINED LEARNING PILOT FAILED: {exc}", file=sys.stderr)
        raise

# Combined-learning pilot entrypoint; workflow dispatch is also available.
