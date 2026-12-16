#!/usr/bin/env python3
"""Compare original and full-corpus-finetuned CELM checkpoints on the untouched 101-item test set."""
import json, math, os, re, sys
from collections import Counter
from pathlib import Path
from supabase import create_client

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference.celm_chat import CELMChat

HELD_OUT_DATASET_ID = "0179ee44-8de2-43c5-ba7a-9e3250e7fa5d"
TRAIN_DATASET_IDS = [
    "05ed0fa6-6e6f-42ad-80d9-415c87abbc8f",
    "a8fe9d2a-768a-4a61-91b6-5e4c3bf27b98",
    "13df9c14-bcde-455d-a417-8018031a5f18",
    "2c970cf3-90cd-4f42-90c5-ee4800e4db12",
]
OUTPUT = Path("celm-heldout-comparison-v1.json")

def required(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value

def fetch_rows(client, dataset_ids, split=None):
    rows, offset, page_size = [], 0, 1000
    while True:
        q = (client.schema("celm").from_("training_examples")
             .select("id,dataset_id,text_content,content_hash,pretraining_split,review_status,quality_status")
             .in_("dataset_id", dataset_ids)
             .eq("review_status", "approved").eq("quality_status", "passed")
             .order("id").range(offset, offset + page_size - 1))
        if split:
            q = q.eq("pretraining_split", split)
        page = q.execute().data or []
        rows.extend(page)
        if len(page) < page_size:
            return rows
        offset += page_size

def parse_task_answer(text):
    task = re.search(r"TASK:\\s*(.*?)\\s*ANSWER:", text, flags=re.I | re.S)
    answer = re.search(r"ANSWER:\\s*(.*?)(?=\\n\\s*(?:WORKING|CHECK|RUBRIC)\\b|$)", text, flags=re.I | re.S)
    if not task or not answer:
        return None
    return task.group(1).strip(), answer.group(1).strip()

def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))

def token_f1(prediction, reference):
    p = re.findall(r"[a-z0-9]+", prediction.lower())
    g = re.findall(r"[a-z0-9]+", reference.lower())
    if not p or not g:
        return 1.0 if p == g else 0.0
    pc, gc = Counter(p), Counter(g)
    overlap = sum((pc & gc).values())
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0

def evaluate(label, checkpoint_path, tokenizer_path, tasks):
    os.environ["CELM_CHECKPOINT"] = str(checkpoint_path)
    os.environ["CELM_TOKENIZER"] = str(tokenizer_path)
    chat = CELMChat()
    scored = []
    for i, (task, reference) in enumerate(tasks, 1):
        prediction = chat.generate("TASK: " + task + "\nANSWER:", max_new_tokens=96)
        exact = normalize(prediction) == normalize(reference)
        scored.append({
            "item": i, "exact_match": exact,
            "token_f1": round(token_f1(prediction, reference), 4),
            "prediction": prediction[:1200],
            "reference_answer": reference[:500],
        })
        print(json.dumps({"checkpoint": label, "item": i, "exact_match": exact,
                          "token_f1": scored[-1]["token_f1"]}), flush=True)
    return {
        "checkpoint": label,
        "exact_match_count": sum(x["exact_match"] for x in scored),
        "exact_match_rate": round(sum(x["exact_match"] for x in scored) / len(scored), 4),
        "mean_token_f1": round(sum(x["token_f1"] for x in scored) / len(scored), 4),
        "per_item": scored,
    }

def main():
    import torch
    torch.set_num_threads(2)
    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))
    held = fetch_rows(client, [HELD_OUT_DATASET_ID], "test")
    if len(held) != 101:
        raise RuntimeError(f"Expected 101 held-out records; got {len(held)}")
    if any(not isinstance(r.get("content_hash"), str) or len(r["content_hash"]) != 64 for r in held):
        raise RuntimeError("Held-out set contains malformed content hashes.")
    if len({r["content_hash"] for r in held}) != 101:
        raise RuntimeError("Held-out set contains duplicate hashes.")
    train = fetch_rows(client, TRAIN_DATASET_IDS)
    train_hashes = {r["content_hash"] for r in train if r.get("content_hash")}
    overlap = train_hashes.intersection(r["content_hash"] for r in held)
    if overlap:
        raise RuntimeError(f"DATA LEAKAGE: {len(overlap)} held-out hashes appear in eligible training datasets.")
    tasks = [parse_task_answer(r["text_content"]) for r in held]
    if any(item is None for item in tasks):
        raise RuntimeError("One or more held-out records do not contain TASK/ANSWER fields.")
    tokenizer = Path(required("CELM_TOKENIZER"))
    base = Path(required("CELM_BASE_CHECKPOINT"))
    tuned = Path(required("CELM_FINETUNED_CHECKPOINT"))
    for path in (tokenizer, base, tuned):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Required artifact missing or empty: {path}")
    baseline = evaluate("original_base_checkpoint", base, tokenizer, tasks)
    finetuned = evaluate("full_corpus_finetuned_v1", tuned, tokenizer, tasks)
    report = {
        "status": "completed",
        "held_out_dataset_id": HELD_OUT_DATASET_ID,
        "held_out_records": len(held),
        "training_dataset_ids_checked": TRAIN_DATASET_IDS,
        "eligible_training_records_checked": len(train),
        "data_leakage_check": {"overlap_count": len(overlap), "passed": True},
        "tokenizer_version": "celm-byte-bpe-0.3",
        "training_performed": False,
        "database_write_performed": False,
        "comparison": {
            "baseline": {k:v for k,v in baseline.items() if k != "per_item"},
            "finetuned": {k:v for k,v in finetuned.items() if k != "per_item"},
            "exact_match_rate_change": round(finetuned["exact_match_rate"] - baseline["exact_match_rate"], 4),
            "mean_token_f1_change": round(finetuned["mean_token_f1"] - baseline["mean_token_f1"], 4),
        },
        "baseline_item_results": baseline["per_item"],
        "finetuned_item_results": finetuned["per_item"],
        "limitations": [
            "Exact match and token F1 are automatic lexical metrics, not full semantic grading.",
            "This test measures task-answer generation, not live retrieval.",
            "The held-out set remains excluded from training and tuning."
        ]
    }
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["comparison"], indent=2), flush=True)

if __name__ == "__main__":
    main()
