#!/usr/bin/env python3
"""CELM model-directed retrieval control pilot.

Unlike the earlier RAG pilot, this experiment does NOT send the user's original
question directly to BM25. TinyGPT must emit a SEARCH or ANSWER action. Python
only parses and executes that action. This is a capability diagnostic: the
current checkpoint was not specifically trained on this action protocol, so
invalid decisions are recorded rather than silently replaced by planner logic.
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from tokenizers import Tokenizer
from supabase import create_client

from experiments.celm_retrieval import (
    GENERAL_DATASET_ID, QA_DATASET_ID, BM25Index, build_documents, fetch_rows,
)
from experiments.train_answer_only_v3 import TinyGPT, EOS_ID

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("CELM_MODEL_RETRIEVAL_OUTPUT_DIR", str(ROOT / "model-retrieval-output")))
BUCKET = "celm-tokenizer-artifacts"
TOKENIZER_PATH = (
    "celm-byte-bpe-0.1-dev/"
    "ba64d4716f14f401a63b9bf6571317b183df5d50111269af40cfedb7eb027f06/"
    "celm-tokenizer.json"
)
MAX_ROUNDS = 3
MAX_ACTION_TOKENS = 48
MAX_ANSWER_TOKENS = 80


def required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value


def load_model(checkpoint_path: Path, tokenizer: Tokenizer):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    if config.get("architecture") != "TinyGPT":
        raise RuntimeError("Unsupported CELM checkpoint architecture.")
    if config.get("vocab_size") != tokenizer.get_vocab_size():
        raise RuntimeError("Checkpoint/tokenizer vocabulary mismatch.")
    model = TinyGPT(
        vocab_size=config["vocab_size"],
        seq_len=config["sequence_length"],
        width=config["width"],
        layers=config["layers"],
        heads=config["heads"],
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, int(config["sequence_length"])


def generate(model, tokenizer, seq_len: int, prompt: str, limit: int) -> str:
    ids = tokenizer.encode(prompt).ids[-seq_len:]
    generated = list(ids)
    with torch.no_grad():
        for _ in range(limit):
            x = torch.tensor([generated[-seq_len:]], dtype=torch.long)
            logits = model(x)[0, -1]
            if not torch.isfinite(logits).all():
                raise RuntimeError("CELM produced non-finite logits.")
            token_id = int(logits.argmax().item())
            if token_id == EOS_ID:
                break
            generated.append(token_id)
    return tokenizer.decode(generated[len(ids):]).strip()


def parse_action(text: str) -> tuple[str, str] | None:
    # The model, not Python, must choose the action and provide its search query.
    match = re.search(r"(?im)^\s*(SEARCH|ANSWER)\s*:\s*(.*)$", text)
    if not match:
        return None
    action, payload = match.group(1).upper(), match.group(2).strip()
    if action == "SEARCH" and len(payload) < 3:
        return None
    return action, payload


def run_question(model, tokenizer, seq_len, index, question: str) -> dict:
    evidence: list[dict] = []
    actions: list[dict] = []
    seen_queries: set[str] = set()
    final_decision = "invalid_model_action"
    final_answer = ""

    for round_no in range(1, MAX_ROUNDS + 1):
        evidence_text = "\n".join(
            f"[{i + 1}] {item['text'][:900]}" for i, item in enumerate(evidence)
        ) or "No evidence retrieved yet."
        prompt = (
            "You control a knowledge retrieval tool. Decide what to do next.\n"
            "Return exactly one line in one of these formats:\n"
            "SEARCH: a focused search query\n"
            "ANSWER: a direct answer using the available evidence\n"
            "Choose SEARCH when more evidence is needed. Choose ANSWER only when "
            "the evidence is sufficient. Do not let the tool choose the query for you.\n"
            f"User question: {question}\n"
            f"Evidence gathered so far:\n{evidence_text}\n"
            "Your next action:"
        )
        raw = generate(model, tokenizer, seq_len, prompt, MAX_ACTION_TOKENS)
        parsed = parse_action(raw)
        if parsed is None:
            actions.append({"round": round_no, "raw_model_output": raw, "parsed": False})
            break

        action, payload = parsed
        actions.append({
            "round": round_no, "raw_model_output": raw,
            "model_selected_action": action, "model_selected_payload": payload,
            "parsed": True,
        })
        if action == "ANSWER":
            final_decision = "model_selected_answer"
            final_answer = payload
            break

        query_key = payload.casefold()
        if query_key in seen_queries:
            final_decision = "model_repeated_search_query"
            break
        seen_queries.add(query_key)
        matches = index.search(payload, top_k=3)
        actions[-1]["retrieval_result_count"] = len(matches)
        if not matches:
            actions[-1]["retrieval_result"] = "no_matches"
        for item in matches:
            if item["doc_id"] not in {x["doc_id"] for x in evidence}:
                evidence.append(item)
        if not matches:
            # The model gets another decision opportunity with the failed search noted.
            evidence_text = "The model-selected query returned no matching corpus passages."
        final_decision = "round_limit_reached"

    if final_decision == "round_limit_reached":
        final_decision = "model_did_not_finish_with_answer"

    if final_decision == "model_selected_answer":
        answer_prompt = (
            "Answer the user's question clearly using the evidence below. "
            "If evidence is insufficient, say so.\n"
            f"Question: {question}\nEvidence:\n"
            + "\n".join(f"[{i + 1}] {x['text'][:900]}" for i, x in enumerate(evidence))
            + "\nAnswer:"
        )
        final_answer = generate(model, tokenizer, seq_len, answer_prompt, MAX_ANSWER_TOKENS)

    return {
        "question": question,
        "model_actions": actions,
        "decision_outcome": final_decision,
        "retrieved_passage_count": len(evidence),
        "retrieved_passages": evidence,
        "generated_answer": final_answer,
    }


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))
    tokenizer_path = OUT / "celm-tokenizer.json"
    tokenizer_path.write_bytes(client.storage.from_(BUCKET).download(TOKENIZER_PATH))
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    checkpoint_path = Path(os.getenv(
        "CELM_CHECKPOINT_PATH", "combined-learning-output/celm-combined-best.pt"
    ))
    if not checkpoint_path.is_file():
        raise RuntimeError(f"Checkpoint not found: {checkpoint_path}")
    model, seq_len = load_model(checkpoint_path, tokenizer)

    general_rows = fetch_rows(client, GENERAL_DATASET_ID)
    qa_rows = fetch_rows(client, QA_DATASET_ID)
    docs = build_documents(general_rows + qa_rows)
    index = BM25Index(docs)

    questions = [
        "Why can a metal spoon feel colder than a wooden spoon in the same room?",
        "How can a farmer reduce soil erosion on a hillside?",
        "What is the difference between encryption and hashing?",
        "Why does a higher demand sometimes increase prices?",
    ]
    results = [run_question(model, tokenizer, seq_len, index, q) for q in questions]
    valid_actions = [
        action for result in results for action in result["model_actions"]
        if action.get("parsed")
    ]
    report = {
        "experiment": "CELM neural-network-directed retrieval control diagnostic",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint_path),
        "retriever": "BM25 over approved, quality-passed training-split corpus rows",
        "indexed_chunks": len(docs),
        "questions_tested": len(results),
        "control_design": {
            "neural_network_generates_search_query": True,
            "neural_network_selects_search_or_answer": True,
            "python_executes_model_selected_search_only": True,
            "python_does_not_fallback_to_original_question": True,
            "maximum_model_decision_rounds": MAX_ROUNDS,
        },
        "evaluation": {
            "valid_model_actions": len(valid_actions),
            "model_selected_search_actions": sum(a.get("model_selected_action") == "SEARCH" for a in valid_actions),
            "model_selected_answer_actions": sum(a.get("model_selected_action") == "ANSWER" for a in valid_actions),
            "questions_with_model_generated_answer": sum(r["decision_outcome"] == "model_selected_answer" for r in results),
        },
        "important_limitations": [
            "This is a diagnostic, not proof that CELM can reliably control retrieval.",
            "The current TinyGPT checkpoint was not trained specifically on the SEARCH/ANSWER control protocol.",
            "Invalid model actions are recorded; Python never substitutes the original question as a retrieval query.",
            "No external web retrieval or learned evidence-sufficiency validation is included.",
            "Human evaluation is required before treating generated answers as reliable.",
        ],
        "results": results,
    }
    report_path = OUT / "celm-model-directed-retrieval-report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "completed",
        "questions_tested": len(results),
        "valid_model_actions": len(valid_actions),
        "model_selected_search_actions": report["evaluation"]["model_selected_search_actions"],
        "model_selected_answer_actions": report["evaluation"]["model_selected_answer_actions"],
        "report": str(report_path),
    }, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"CELM MODEL-DIRECTED RETRIEVAL FAILED: {exc}", file=sys.stderr)
        raise
