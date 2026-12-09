#!/usr/bin/env python3
"""Evaluate a frozen CELM pilot on the separate 101-record held-out set."""
from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from supabase import create_client
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
INPUT = Path(os.getenv("CELM_LM_INPUT_DIR", str(ROOT / "lm-input")))
OUTPUT = Path(os.getenv("CELM_LM_OUTPUT_DIR", str(ROOT / "lm-evaluation-output")))
PILOT_DATASET_ID = "05ed0fa6-6e6f-42ad-80d9-415c87abbc8f"
HELD_OUT_DATASET_ID = "0179ee44-8de2-43c5-ba7a-9e3250e7fa5d"
BUCKET = "celm-tokenizer-artifacts"
TOKENIZER_PATH = "celm-byte-bpe-0.1-dev/ba64d4716f14f401a63b9bf6571317b183df5d50111269af40cfedb7eb027f06/celm-tokenizer.json"
PAD_ID, EOS_ID = 1, 4
MAX_NEW_TOKENS = 96

sys.path.insert(0, str(ROOT))
from experiments.train_tiny_lm import TinyGPT, Blocks, encode_blocks, SEQ_LEN  # noqa: E402


def required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value


def fetch_all(client, dataset_id: str, split: str):
    rows, offset, page_size = [], 0, 1000
    while True:
        response = (client.schema("celm").from_("training_examples")
            .select("text_content,content_hash,source_label,pretraining_split,review_status,quality_status")
            .eq("dataset_id", dataset_id).eq("pretraining_split", split)
            .eq("review_status", "approved").eq("quality_status", "passed")
            .order("id").range(offset, offset + page_size - 1).execute())
        page = response.data or []
        rows.extend(page)
        if len(page) < page_size:
            break
        offset += page_size
    return rows


def token_f1(prediction: str, reference: str) -> float:
    pred = re.findall(r"[a-z0-9]+", prediction.lower())
    gold = re.findall(r"[a-z0-9]+", reference.lower())
    if not pred or not gold:
        return 1.0 if pred == gold else 0.0
    pc, gc = Counter(pred), Counter(gold)
    overlap = sum((pc & gc).values())
    precision, recall = overlap / len(pred), overlap / len(gold)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def parse_task_answer(text: str):
    task = re.search(r"TASK:\\s*(.*?)\\s*ANSWER:", text, flags=re.I | re.S)
    answer = re.search(r"ANSWER:\\s*(.*?)(?=\\n\\s*(?:WORKING|CHECK|RUBRIC)\\b|$)", text, flags=re.I | re.S)
    if not task or not answer:
        return None
    return task.group(1).strip(), answer.group(1).strip()


def generate(model, tokenizer, prompt: str, seq_len: int):
    ids = tokenizer.encode(prompt).ids
    if not ids:
        return ""
    generated = list(ids[-seq_len:])
    with torch.no_grad():
        for _ in range(MAX_NEW_TOKENS):
            context = torch.tensor([generated[-seq_len:]], dtype=torch.long)
            logits = model(context)[0, -1]
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite model logits during held-out generation.")
            next_id = int(torch.argmax(logits).item())
            if next_id == EOS_ID:
                break
            generated.append(next_id)
    return tokenizer.decode(generated[len(ids[-seq_len:]):])


def main():
    torch.set_num_threads(2)
    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))

    test_rows = fetch_all(client, HELD_OUT_DATASET_ID, "test")
    pilot_rows = fetch_all(client, PILOT_DATASET_ID, "train") + fetch_all(client, PILOT_DATASET_ID, "validation")
    if len(test_rows) != 101:
        raise RuntimeError(f"Expected exactly 101 approved held-out test rows; found {len(test_rows)}.")
    if any(not isinstance(r.get("text_content"), str) or not r["text_content"].strip() for r in test_rows):
        raise RuntimeError("Held-out set contains an empty or invalid text record.")
    test_hashes = [r.get("content_hash") for r in test_rows]
    if any(not isinstance(h, str) or len(h) != 64 for h in test_hashes):
        raise RuntimeError("Held-out set contains a missing or malformed content hash.")
    if len(set(test_hashes)) != len(test_hashes):
        raise RuntimeError("Held-out set contains duplicate content hashes.")
    pilot_hashes = {r.get("content_hash") for r in pilot_rows}
    overlap = set(test_hashes) & pilot_hashes
    if overlap:
        raise RuntimeError(f"Data leakage check failed: {len(overlap)} held-out hashes also occur in pilot train/validation.")

    tokenizer_path = INPUT / "celm-tokenizer.json"
    checkpoint_path = INPUT / "celm-tiny-lm.pt"
    if not tokenizer_path.is_file() or not checkpoint_path.is_file():
        raise RuntimeError("Pilot artifact must contain celm-tokenizer.json and celm-tiny-lm.pt.")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config.get("vocab_size") != tokenizer.get_vocab_size():
        raise RuntimeError("Checkpoint and tokenizer vocabulary sizes do not match.")
    if config.get("pad_token_id") != PAD_ID or config.get("eos_token_id") != EOS_ID:
        raise RuntimeError("Checkpoint special-token IDs do not match the evaluator.")
    seq_len = int(config["sequence_length"])
    model = TinyGPT(config["vocab_size"], seq_len, config["width"], config["layers"], config["heads"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    texts = [r["text_content"] for r in test_rows]
    blocks = encode_blocks(tokenizer, texts)
    loader = DataLoader(Blocks(blocks), batch_size=8, shuffle=False)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="sum")
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            total_loss += float(loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item())
            total_tokens += int(y.ne(PAD_ID).sum().item())
    if total_tokens == 0:
        raise RuntimeError("No non-padding tokens in held-out evaluation.")
    test_loss = total_loss / total_tokens

    scored, category_scores = [], defaultdict(list)
    parseable = 0
    for index, row in enumerate(test_rows):
        parsed = parse_task_answer(row["text_content"])
        if not parsed:
            continue
        task, reference = parsed
        prediction = generate(model, tokenizer, "TASK: " + task + "\\nANSWER:", seq_len)
        exact = normalize(prediction) == normalize(reference)
        f1 = token_f1(prediction, reference)
        label = row.get("source_label") or "uncategorized"
        topic = re.search(r"topic:\\s*([^|]+)", label, flags=re.I)
        category = topic.group(1).strip() if topic else "uncategorized"
        category_scores[category].append({"exact_match": exact, "token_f1": f1})
        scored.append({"item": index + 1, "category": category, "exact_match": exact, "token_f1": round(f1, 4)})
        parseable += 1

    if parseable < 90:
        raise RuntimeError(f"Only {parseable}/101 records matched the TASK/ANSWER format; refusing to report an incomplete evaluation.")

    exact_count = sum(1 for item in scored if item["exact_match"])
    mean_f1 = sum(item["token_f1"] for item in scored) / len(scored)
    category_report = {
        name: {
            "items": len(values),
            "exact_match_rate": round(sum(v["exact_match"] for v in values) / len(values), 4),
            "mean_token_f1": round(sum(v["token_f1"] for v in values) / len(values), 4),
        }
        for name, values in sorted(category_scores.items())
    }
    report = {
        "experiment": "CELM frozen tiny language-model held-out evaluation",
        "status": "completed",
        "pilot_dataset_id": PILOT_DATASET_ID,
        "held_out_dataset_id": HELD_OUT_DATASET_ID,
        "held_out_records": len(test_rows),
        "parsed_task_answer_records": parseable,
        "data_leakage_check": {"pilot_train_validation_hash_overlap": len(overlap), "passed": True},
        "model_checkpoint": checkpoint_path.name,
        "tokenizer_vocab_size": tokenizer.get_vocab_size(),
        "sequence_length": seq_len,
        "teacher_forced_test_loss_per_token": round(test_loss, 6),
        "teacher_forced_test_perplexity": round(math.exp(test_loss), 4) if test_loss < 80 else None,
        "generation": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "exact_match_count": exact_count,
            "exact_match_rate": round(exact_count / len(scored), 4),
            "mean_whitespace_token_f1": round(mean_f1, 4),
            "note": "Automatic lexical metrics are imperfect; they do not replace human rubric grading. No held-out text, reference answers, or model generations are included in this public artifact."
        },
        "category_results": category_report,
        "per_item_scores_only": scored,
        "training_performed": False,
        "database_write_performed": False,
        "limitations": [
            "This evaluates one small CPU pilot checkpoint only.",
            "Greedy generation and lexical overlap can under/over-score semantically correct answers.",
            "The 101 held-out records must remain excluded from all training and tuning."
        ]
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "celm-held-out-evaluation-report.json").write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps({
        "status": "completed",
        "held_out_records": len(test_rows),
        "test_loss": round(test_loss, 6),
        "exact_match_rate": report["generation"]["exact_match_rate"],
        "mean_token_f1": report["generation"]["mean_whitespace_token_f1"],
        "leakage_check": "passed"
    }), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"CELM HELD-OUT EVALUATION FAILED: {exc}", file=sys.stderr)
        raise
