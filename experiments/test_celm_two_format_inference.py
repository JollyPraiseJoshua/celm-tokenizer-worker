#!/usr/bin/env python3
"""Evaluate the newly fine-tuned two-format CELM checkpoint through production inference.

This is an inference-only test. It does not train, insert, update, or delete data.
"""
from __future__ import annotations

import json
import os
import sys

import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inference.celm_chat import CELMChat, answer
from experiments.celm_prompt_format import build_answer_prompt, build_query_prompt

OUT = Path("celm-two-format-inference-report.json")

LIVE_CASES = [
    {
        "id": "internal_corpus_lookup",
        "question": "Search CELM's approved internal English training corpus for information about how a language model is trained. Summarize what the retrieved records say.",
    },
    {
        "id": "internet_current_fact",
        "question": "Search the internet and use an official Python.org source to identify the latest stable Python release and its exact release date. Give the source URL.",
    },
    {
        "id": "internet_multistep_reading",
        "question": "Find the latest stable Python release, search for its official Python.org announcement, read that page, and summarize the important changes with the exact source URL.",
    },
]

def trace_generation(model, prompt: str, steps: int = 12) -> dict:
    """Expose token IDs and top candidates so text decoding can be separated from model choice."""
    ids = model.tokenizer.encode(prompt).ids
    generated = list(ids)
    trace = []
    with torch.no_grad():
        for step in range(steps):
            x = torch.tensor([generated[-model.max_context:]], dtype=torch.long)
            logits = model.model(x)[0, -1]
            values, indices = torch.topk(logits, k=min(8, logits.numel()))
            candidates = []
            for value, token_id in zip(values.tolist(), indices.tolist()):
                candidates.append({
                    "token_id": int(token_id),
                    "token_piece": model.tokenizer.id_to_token(int(token_id)),
                    "decoded_piece": model.tokenizer.decode([int(token_id)]),
                    "logit": float(value),
                })
            chosen = int(indices[0].item())
            trace.append({"step": step + 1, "chosen_token_id": chosen,
                          "chosen_piece": model.tokenizer.id_to_token(chosen),
                          "chosen_decoded": model.tokenizer.decode([chosen]),
                          "top_candidates": candidates})
            if chosen == model.eos_id:
                break
            generated.append(chosen)
    continuation = generated[len(ids):]
    return {
        "prompt_token_count": len(ids),
        "prompt_last_tokens": [
            {"id": int(i), "piece": model.tokenizer.id_to_token(int(i)),
             "decoded": model.tokenizer.decode([int(i)])}
            for i in ids[-12:]
        ],
        "generated_token_ids": continuation,
        "decoded_output": model.tokenizer.decode(continuation),
        "steps": trace,
    }


def tokenizer_roundtrip(model) -> dict:
    samples = [":", "CELM|Q: test|E: evidence|A:",
               "INTERNAL: language model training", "WEB: latest Python release", "NONE"]
    output = []
    for sample in samples:
        encoded = model.tokenizer.encode(sample)
        output.append({
            "text": sample,
            "token_ids": encoded.ids,
            "token_pieces": encoded.tokens,
            "decoded": model.tokenizer.decode(encoded.ids),
            "roundtrip_matches": model.tokenizer.decode(encoded.ids) == sample,
        })
    return {"samples": output}


def main() -> None:
    model = CELMChat()
    evidence = [{
        "kind": "internal",
        "id": "SEED-PHOTOSYNTHESIS",
        "title": "Photosynthesis reference",
        "content": (
            "Photosynthesis is the process by which green plants convert light energy "
            "into chemical energy stored in sugars. It uses carbon dioxide and water "
            "and releases oxygen."
        ),
    }]
    generated_answer = model.generate_answer(
        "What is photosynthesis, and what happens to the light energy?",
        evidence,
    )
    answer_prompt = build_answer_prompt(
        "What is photosynthesis, and what happens to the light energy?",
        "Photosynthesis converts light energy into chemical energy stored in sugars."
    )
    query_prompt = build_query_prompt(
        "Find relevant records in the internal corpus about language-model training.", ""
    )
    token_diagnostics = {
        "tokenizer_roundtrip": tokenizer_roundtrip(model),
        "answer_first_steps": trace_generation(model, answer_prompt, steps=12),
        "query_first_steps": trace_generation(model, query_prompt, steps=12),
    }
    answer_terms = ["photosynthesis", "light", "chemical"]
    answer_quality_signals = {
        term: term in generated_answer.lower() for term in answer_terms
    }

    query_probes = []
    for label, question, probe_evidence in [
        ("internal", "Find relevant records in the internal corpus about language-model training.", []),
        ("internet", "Find the latest official Python release on the internet.", []),
        ("read_page", "Search for and read the official Python release announcement.", []),
    ]:
        raw = model.decide_queries(question, probe_evidence)
        try:
            parsed = model.parse_queries(raw)
            parse_error = None
        except Exception as exc:
            parsed = []
            parse_error = f"{type(exc).__name__}: {exc}"
        query_probes.append({
            "id": label,
            "question": question,
            "raw_query_generation": raw,
            "parsed_actions": parsed,
            "parse_error": parse_error,
            "valid_target": parse_error is None,
        })

    live_results = []
    for case in LIVE_CASES:
        try:
            result = answer(case["question"], max_actions=6)
            actions = result.get("actions_completed", [])
            action_types = [
                item.get("neural_network_query_target", {}).get("action")
                for item in actions
            ]
            live_results.append({
                "case_id": case["id"],
                "question": case["question"],
                "status": result.get("status"),
                "answer": result.get("answer"),
                "actions_completed": actions,
                "action_types": action_types,
                "citations": result.get("citations", []),
                "evidence_returned": result.get("evidence_returned"),
                "error": result.get("controller_error"),
            })
        except Exception as exc:
            live_results.append({
                "case_id": case["id"],
                "question": case["question"],
                "status": "test_error",
                "error": f"{type(exc).__name__}: {exc}",
            })

    all_actions = [
        action
        for case in live_results
        for action in case.get("actions_completed", [])
    ]
    internal_calls = [
        action for action in all_actions
        if action.get("neural_network_query_target", {}).get("action") == "search_internal"
    ]
    web_calls = [
        action for action in all_actions
        if action.get("neural_network_query_target", {}).get("action") == "search_web"
    ]
    read_calls = [
        action for action in all_actions
        if action.get("neural_network_query_target", {}).get("action") == "read_webpage"
    ]

    report = {
        "test_name": "CELM two-format answer and live retrieval evaluation",
        "status": "completed",
        "checkpoint": os.getenv("CELM_CHECKPOINT"),
        "tokenizer": os.getenv("CELM_TOKENIZER"),
        "token_generation_diagnostics": token_diagnostics,
        "answer_generation": {
            "question": "What is photosynthesis, and what happens to the light energy?",
            "supplied_evidence": evidence,
            "generated_answer": generated_answer,
            "expected_concept_signals": answer_quality_signals,
            "nonempty": bool(generated_answer.strip()),
        },
        "query_generation_probes": query_probes,
        "live_retrieval_cases": live_results,
        "capability_summary": {
            "answer_generation": "nonempty_output" if generated_answer.strip() else "failed",
            "valid_query_target_count": sum(x["valid_target"] for x in query_probes),
            "internal_search_actions": len(internal_calls),
            "web_search_actions": len(web_calls),
            "webpage_read_actions": len(read_calls),
            "internal_retrieval_exercised": bool(internal_calls),
            "internet_retrieval_exercised": bool(web_calls),
            "multi_step_search_then_read_observed": bool(web_calls and read_calls),
            "final_answer_cases": sum(
                x.get("status") == "neural_network_generated_answer"
                for x in live_results
            ),
        },
        "training_performed": False,
        "database_writes_performed": False,
        "held_out_evaluation_records_used": 0,
        "limitations": [
            "A nonempty answer is not proof of factual correctness.",
            "Retrieval is counted only when the model emits an action and the live Edge Function executes it.",
            "The report records outputs and sources for human review; it does not claim a benchmark-grade accuracy score.",
        ],
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["capability_summary"], ensure_ascii=False), flush=True)
    print(f"REPORT_WRITTEN={OUT}", flush=True)

if __name__ == "__main__":
    main()
