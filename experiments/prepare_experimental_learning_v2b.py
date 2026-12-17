#!/usr/bin/env python3
"""Read-only quality audit for CELM experimental-learning v2-B.

This script NEVER creates train/validation files, changes Supabase rows,
queries the reserved 101 evaluation set, or modifies any model checkpoint.
It reports structural, duplicate, heuristic quality, and tokenizer findings.
"""
from __future__ import annotations
import hashlib, json, os, re, unicodedata
from collections import Counter
from pathlib import Path
from supabase import create_client
from tokenizers import Tokenizer

PROJECT_URL = os.environ.get("SUPABASE_URL", "").strip()
SERVICE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
TOKENIZER_PATH = Path("tokenizer-artifact/celm-tokenizer.json")
OUT = Path("experimental-learning-v2b-audit")
DATASETS = [
    ("05ed0fa6-6e6f-42ad-80d9-415c87abbc8f", "single_turn_qa"),
    ("a8fe9d2a-768a-4a61-91b6-5e4c3bf27b98", "conversational_qa"),
]
MAX_SEQ = 128
GENERIC_PHRASES = (
    "please provide more context", "it depends on the context",
    "explain which conditions", "what further evidence is needed",
    "i can help you with that", "let me know if you need",
    "as an ai language model", "here is a general explanation",
)
META_PHRASES = (
    "explain which conditions", "what further evidence is needed",
    "describe what should be", "the answer should explain",
    "you should explain", "provide an explanation of",
)
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

def norm(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", value).strip()).casefold()

def fetch_rows(client, dataset_id):
    rows, offset, page = [], 0, 500
    while True:
        result = (client.schema("celm").from_("training_examples")
            .select("id,dataset_id,text_content,content_type,review_status,quality_status")
            .eq("dataset_id", dataset_id)
            .eq("review_status", "approved")
            .eq("quality_status", "passed")
            .eq("content_type", "qa")
            .order("id").range(offset, offset + page - 1).execute())
        part = result.data or []
        rows.extend(part)
        print(f"{dataset_id}: read {len(rows)} eligible source rows", flush=True)
        if len(part) < page:
            break
        offset += page
    return rows

def parse_single(text):
    match = re.fullmatch(r"\s*Question:\s*(.*?)\s*Answer:\s*(.*?)\s*", text, re.S | re.I)
    if not match:
        return None
    question, answer = match.group(1).strip(), match.group(2).strip()
    return (question, answer) if question and answer else None

def parse_dialogue(text):
    markers = list(re.finditer(r"(?m)^(User|Assistant):[ \t]*", text))
    turns = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        body = text[marker.end():end].strip()
        if body:
            turns.append((marker.group(1), body))
    if not turns or any(role not in ("User", "Assistant") for role, _ in turns):
        return []
    pairs, index = [], 0
    while index < len(turns):
        if index + 1 >= len(turns):
            return []
        user_role, question = turns[index]
        answer_role, answer = turns[index + 1]
        if user_role != "User" or answer_role != "Assistant":
            return []
        pairs.append((question, answer))
        index += 2
    return pairs

def quality_flags(question, answer):
    flags = []
    q, a = norm(question), norm(answer)
    if len(q) < 4: flags.append("question_too_short")
    if len(a) < 12: flags.append("answer_too_short")
    if not re.search(r"[.!?。！？]$", answer.strip()):
        flags.append("answer_missing_terminal_punctuation")
    sentences = [norm(x) for x in SENTENCE_SPLIT.split(answer.strip()) if norm(x)]
    counts = Counter(sentences)
    if any(count > 1 for count in counts.values()):
        flags.append("repeated_sentence")
    words = re.findall(r"\b[\w']+\b", a)
    if len(words) >= 12:
        ngrams = [" ".join(words[i:i+5]) for i in range(len(words)-4)]
        if len(ngrams) != len(set(ngrams)):
            flags.append("repeated_five_word_phrase")
    if any(phrase in a for phrase in GENERIC_PHRASES):
        flags.append("generic_or_filler_answer")
    if any(phrase in a for phrase in META_PHRASES):
        flags.append("meta_instruction_instead_of_answer")
    if q and a == q:
        flags.append("answer_repeats_question")
    if len(words) > 2 and len(set(words)) / len(words) < 0.35:
        flags.append("low_vocabulary_diversity")
    return flags

def main():
    if not PROJECT_URL.startswith("https://") or ".supabase.co" not in PROJECT_URL:
        raise RuntimeError("SUPABASE_URL must be a valid https://<project-ref>.supabase.co URL.")
    if not SERVICE_KEY:
        raise RuntimeError("SUPABASE_SERVICE_ROLE_KEY is missing; configure the GitHub secret.")
    if not TOKENIZER_PATH.is_file():
        raise RuntimeError("Tokenizer artifact missing.")
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    if tokenizer.get_vocab_size() != 32000:
        raise RuntimeError("Tokenizer vocabulary mismatch; expected 32000.")
    client = create_client(PROJECT_URL, SERVICE_KEY)

    OUT.mkdir(parents=True, exist_ok=True)
    summary, flagged, clean_candidates = {}, [], []
    global_hashes = {}
    totals = Counter()

    for dataset_id, kind in DATASETS:
        rows = fetch_rows(client, dataset_id)
        stats = Counter()
        for row in rows:
            record_id = str(row["id"])
            raw = row.get("text_content") or ""
            if not raw.strip():
                stats["empty_record"] += 1
                flagged.append({"dataset_id": dataset_id, "record_id": record_id,
                    "source_kind": kind, "flags": ["empty_record"], "excerpt": ""})
                continue
            parsed = [parse_single(raw)] if kind == "single_turn_qa" else parse_dialogue(raw)
            if not parsed or any(item is None for item in parsed):
                stats["malformed_record"] += 1
                flagged.append({"dataset_id": dataset_id, "record_id": record_id,
                    "source_kind": kind, "flags": ["malformed_record_or_role_sequence"],
                    "excerpt": raw[:700]})
                continue
            record_flags = []
            if kind == "conversational_qa":
                role_count = len(re.findall(r"(?m)^(User|Assistant):", raw))
                if role_count != len(parsed) * 2:
                    record_flags.append("suspicious_role_structure")
            for turn_index, (question, answer) in enumerate(parsed):
                flags = quality_flags(question, answer)
                encoded = tokenizer.encode("CELM|Q:" + question + "|A:" + answer)
                token_count = len(encoded.ids) + 1
                if token_count > MAX_SEQ:
                    flags.append("token_sequence_over_128")
                pair_hash = hashlib.sha256((norm(question) + "\0" + norm(answer)).encode()).hexdigest()
                if pair_hash in global_hashes:
                    flags.append("duplicate_normalized_pair")
                    stats["duplicate_pairs"] += 1
                else:
                    global_hashes[pair_hash] = f"{dataset_id}:{record_id}:{turn_index}"
                stats["turns_checked"] += 1
                stats["flagged_turns"] += bool(flags)
                if flags:
                    record_flags.extend(flags)
                    flagged.append({"dataset_id": dataset_id, "record_id": record_id,
                        "turn_index": turn_index, "source_kind": kind,
                        "flags": sorted(set(flags)), "question_excerpt": question[:350],
                        "answer_excerpt": answer[:700], "token_count": token_count})
                else:
                    clean_candidates.append({"dataset_id": dataset_id, "record_id": record_id,
                        "turn_index": turn_index, "source_kind": kind,
                        "question_excerpt": question[:350], "answer_excerpt": answer[:700],
                        "token_count": token_count})
            stats["records_structurally_parsed"] += 1
            stats["records_with_any_flag"] += bool(record_flags)
        summary[dataset_id] = {"source_kind": kind, "eligible_source_records_read": len(rows),
            **dict(stats)}
        totals.update(stats)

    report = {
        "experiment": "CELM experimental learning v2-B read-only verification audit",
        "status": "AUDIT_ONLY_NOT_APPROVED_FOR_TRAINING",
        "source_datasets": summary,
        "totals": dict(totals),
        "tokenizer": {"artifact": "celm-tokenizer-artifacts", "expected_version": "celm-byte-bpe-0.3",
            "vocab_size": tokenizer.get_vocab_size(), "sequence_limit": MAX_SEQ,
            "tokenizer_retrained": False},
        "reserved_101_evaluation_dataset_queried": False,
        "retrieval_control_dataset_included": False,
        "outputs": {"flagged_records": len(flagged), "unflagged_turn_candidates": len(clean_candidates),
            "training_jsonl_created": False, "validation_jsonl_created": False},
        "limitations": [
            "Heuristic checks flag suspicious content but cannot establish factual correctness.",
            "Unflagged records are candidates only, not approved training examples.",
            "Human review and correction are required before a separate training-preparation gate."
        ],
        "isolation": {"supabase_writes": False, "source_rows_modified": False,
            "checkpoint_modified": False, "training_started": False,
            "reserved_101_evaluation_records_read": False}
    }
    (OUT / "audit-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "flagged-records.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in flagged), encoding="utf-8")
    # Small review sample only; full unflagged candidate export is deliberately withheld.
    sample = clean_candidates[:100]
    (OUT / "unflagged-review-sample.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in sample), encoding="utf-8")
    print(json.dumps({"status": report["status"], "source_datasets": summary,
        "flagged_records": len(flagged), "unflagged_review_sample": len(sample),
        "training_files_created": False}, indent=2), flush=True)

if __name__ == "__main__":
    main()
