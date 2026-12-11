#!/usr/bin/env python3
"""Experimental end-to-end CELM retrieval-augmented neural answer generation.

The BM25 retriever finds corpus passages; the trained TinyGPT receives those
passages in its input context and generates an answer. This is an integration
pilot, not a claim that the small model is already reliable.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import torch
from tokenizers import Tokenizer
from supabase import create_client

from experiments.celm_retrieval import (
    GENERAL_DATASET_ID, QA_DATASET_ID, BM25Index, build_documents, fetch_rows,
)
from experiments.train_answer_only_v3 import TinyGPT, PAD_ID, EOS_ID

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("CELM_RAG_OUTPUT_DIR", str(ROOT / "rag-output")))
BUCKET = "celm-tokenizer-artifacts"
TOKENIZER_PATH = (
    "celm-byte-bpe-0.1-dev/"
    "ba64d4716f14f401a63b9bf6571317b183df5d50111269af40cfedb7eb027f06/"
    "celm-tokenizer.json"
)
QUESTIONS = [
    "Why does a metal spoon feel colder than a wooden spoon at the same room temperature?",
    "How does water move through evaporation, condensation and precipitation?",
    "How do antibiotics differ from medicines used against viral infections?",
    "What is the difference between encryption and hashing?",
    "Why is division by zero undefined in ordinary arithmetic?",
    "How do plants use sunlight to make food?",
    "Why can increasing demand raise prices when supply does not change?",
    "How can a farmer reduce soil erosion on a slope?",
]

def required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value

def build_model(checkpoint_path: Path, tokenizer: Tokenizer):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    if config.get("architecture") != "TinyGPT":
        raise RuntimeError("Checkpoint is not a supported CELM TinyGPT model.")
    if config.get("vocab_size") != tokenizer.get_vocab_size():
        raise RuntimeError("Checkpoint and tokenizer vocabulary sizes do not match.")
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

def generate_with_evidence(model, tokenizer, seq_len: int, question: str,
                           passages: list[dict], max_new_tokens: int = 80) -> dict:
    # Keep evidence short enough to fit the pilot model's small context window.
    evidence_parts = []
    for item in passages[:3]:
        words = item["text"].split()
        evidence_parts.append(" ".join(words[:65]))
    evidence = "\n".join(
        f"[Evidence {i + 1}] {part}" for i, part in enumerate(evidence_parts)
    )
    prompt = (
        "Relevant information from the CELM knowledge corpus:\n"
        + (evidence if evidence else "No relevant corpus passages were found.")
        + "\n\nQuestion: " + question + "\nAnswer:"
    )
    ids = tokenizer.encode(prompt).ids
    if len(ids) >= seq_len:
        # Preserve the question and answer cue; trim evidence from the front.
        question_ids = tokenizer.encode("\n\nQuestion: " + question + "\nAnswer:").ids
        room = max(1, seq_len - len(question_ids))
        ids = ids[-(room + len(question_ids)):-len(question_ids)] + question_ids
    ids = ids[-seq_len:]
    generated = list(ids)
    ended = False
    with torch.no_grad():
        for _ in range(max_new_tokens):
            context = torch.tensor([generated[-seq_len:]], dtype=torch.long)
            logits = model(context)[0, -1]
            if not torch.isfinite(logits).all():
                raise RuntimeError("CELM produced non-finite generation logits.")
            next_id = int(logits.argmax().item())
            if next_id == EOS_ID:
                ended = True
                break
            generated.append(next_id)
    answer_ids = generated[len(ids):]
    return {
        "answer": tokenizer.decode(answer_ids).strip(),
        "generated_tokens": len(answer_ids),
        "ended_with_eos": ended,
        "hit_generation_limit": len(answer_ids) >= max_new_tokens,
        "evidence_passed_to_model": evidence_parts,
    }

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))

    # Load the exact tokenizer and checkpoint produced by the preceding training step.
    tokenizer_path = OUT / "celm-tokenizer.json"
    tokenizer_path.write_bytes(client.storage.from_(BUCKET).download(TOKENIZER_PATH))
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    checkpoint_path = Path(os.getenv(
        "CELM_CHECKPOINT_PATH", "combined-learning-output/celm-combined-best.pt"
    ))
    if not checkpoint_path.is_file():
        raise RuntimeError(f"Trained CELM checkpoint not found: {checkpoint_path}")
    model, seq_len = build_model(checkpoint_path, tokenizer)

    general_rows = fetch_rows(client, GENERAL_DATASET_ID)
    qa_rows = fetch_rows(client, QA_DATASET_ID)
    rows = general_rows + qa_rows
    docs = build_documents(rows)
    index = BM25Index(docs)

    results = []
    for question in QUESTIONS:
        matches = index.search(question, top_k=3)
        generated = generate_with_evidence(model, tokenizer, seq_len, question, matches)
        results.append({
            "question": question,
            "retrieval_status": "matched" if matches else "no_match",
            "retrieved_passages": matches,
            "neural_generation": generated,
        })

    report = {
        "experiment": "CELM retrieval-connected neural generation pilot",
        "model": "trained TinyGPT checkpoint from combined general + Q&A training",
        "retriever": "BM25 over approved, quality-passed training corpus",
        "general_training_rows_indexed": len(general_rows),
        "qa_training_rows_indexed": len(qa_rows),
        "indexed_chunks": len(docs),
        "questions_tested": len(results),
        "questions_with_retrieval_matches": sum(r["retrieval_status"] == "matched" for r in results),
        "integration": {
            "retrieved_passages_are_inserted_into_neural_model_input": True,
            "same_trained_neural_network_generates_final_answer": True,
            "question_planner_used": False,
            "external_web_search_used": False,
        },
        "limitations": [
            "This is an experimental integration of a small pilot model, not a production assistant.",
            "The model was trained mainly on question-answer prompts without retrieved-context examples; evidence conditioning may therefore be weak.",
            "BM25 is lexical retrieval and may miss semantically related passages with different wording.",
            "No learned evidence-sufficiency gate or web fallback is implemented in this milestone.",
            "Generated answers require human evaluation; retrieval matches do not guarantee correctness."
        ],
        "results": results,
    }
    report_path = OUT / "celm-retrieval-connected-generation-report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "completed",
        "indexed_chunks": len(docs),
        "questions_tested": len(results),
        "questions_with_matches": report["questions_with_retrieval_matches"],
        "checkpoint_loaded": True,
        "retrieved_evidence_passed_to_neural_network": True,
        "report": str(report_path),
    }, indent=2), flush=True)

if __name__ == "__main__":
    main()
