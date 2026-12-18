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
    "bb6ffa91-beeb-415e-ab5b-ec896dbd6eb6",
    "fbce740a-d6d5-450e-81d8-8a68bfa4a8e6",
    "c3a4d0a1-0f9c-4d65-8f23-9a8f6b3d2e71",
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
    """Return one or more (question, reference answer) pairs from a corpus record."""
    text = (text or "").strip()
    if not text:
        return []

    # Standard single-task records.
    task = re.search(
        r"^\s*TASK:\s*(.*?)\s*^\s*(?:REFERENCE\s+)?ANSWER:\s*(.*?)(?=^\s*(?:WORKING|CHECK|RUBRIC)\b|\Z)",
        text, flags=re.I | re.S | re.M
    )
    if task:
        question, answer = task.group(1).strip(), task.group(2).strip()
        return [(question, answer)] if question and answer else []

    # Question-set records: Q:/Q1:/Q2: paired with A: or ANSWER:.
    q_matches = list(re.finditer(r"^\s*Q\d*\s*:\s*", text, flags=re.I | re.M))
    if not q_matches:
        return []
    prefix = text[:q_matches[0].start()].strip()
    pairs = []
    for index, q_match in enumerate(q_matches):
        q_end = q_matches[index + 1].start() if index + 1 < len(q_matches) else len(text)
        section = text[q_match.end():q_end]
        answer_match = re.search(r"^\s*(?:A|(?:REFERENCE\s+)?ANSWER)\s*:\s*", section, flags=re.I | re.M)
        if not answer_match:
            return []
        question = section[:answer_match.start()].strip()
        answer = re.split(
            r"^\s*(?:WORKING|CHECK|RUBRIC)\b",
            section[answer_match.end():], maxsplit=1, flags=re.I | re.M
        )[0].strip()
        if not question or not answer:
            return []
        if prefix:
            question = prefix + "\n\n" + question
        pairs.append((question, answer))
    return pairs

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
    tasks = []
    parsed_record_count = 0
    for row in held:
        parsed = parse_task_answer(row.get("text_content", ""))
        if not parsed:
            raise RuntimeError(f"Could not parse held-out record {row.get('id')}: expected TASK/ANSWER or Q/A fields.")
        parsed_record_count += 1
        tasks.extend(parsed)
    if parsed_record_count != 101 or not tasks:
        raise RuntimeError(f"Parser coverage failure: parsed {parsed_record_count}/101 records and {len(tasks)} question-answer items.")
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
        "parsed_held_out_records": parsed_record_count,
        "evaluation_items": len(tasks),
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
