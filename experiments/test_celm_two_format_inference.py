#!/usr/bin/env python3
"""Inference-only, broad CELM capability evaluation.

Exercises the current trained checkpoint without optimizer steps, corpus writes,
or held-out evaluation records. Reports raw generations and live gateway traces;
it deliberately separates execution from correctness judgments.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from inference.celm_chat import CELMChat, answer
from experiments.celm_prompt_format import build_answer_prompt, build_query_prompt

OUT = Path("celm-two-format-inference-report.json")

ANSWER_CASES = [
    {
        "id": "basic_factual_answer",
        "question": "What is photosynthesis?",
        "evidence": [{"kind": "internal", "id": "P1", "title": "Photosynthesis",
            "content": "Photosynthesis is the process by which green plants use sunlight, water, and carbon dioxide to make glucose. Oxygen is released as a by-product."}],
        "signals": ["photosynthesis", "light", "glucose"],
    },
    {
        "id": "conceptual_explanation",
        "question": "Explain how HTTP request and response communication works.",
        "evidence": [{"kind": "internal", "id": "H1", "title": "HTTP basics",
            "content": "HTTP is an application-layer protocol. A client sends a request containing a method, URL, headers, and sometimes a body. A server processes it and returns a response with a status code, headers, and sometimes a body."}],
        "signals": ["client", "server", "request", "response"],
    },
    {
        "id": "multi_step_reasoning",
        "question": "A plant receives light but has no water. Can it continue normal photosynthesis? Explain why.",
        "evidence": [{"kind": "internal", "id": "P2", "title": "Photosynthesis requirements",
            "content": "Photosynthesis requires light energy, water, and carbon dioxide. Water supplies electrons and hydrogen used in the reactions. Without water, normal photosynthesis cannot continue."}],
        "signals": ["water", "photosynthesis", "light"],
    },
    {
        "id": "procedural_explanation",
        "question": "Explain the main steps a web browser follows when a user opens a website.",
        "evidence": [{"kind": "internal", "id": "W1", "title": "Browser navigation",
            "content": "The browser resolves the domain name using DNS, establishes a connection to the server (usually TLS over TCP or QUIC), sends an HTTP request, receives the response, parses HTML, fetches linked resources, builds the DOM and CSSOM, performs layout, and paints the page."}],
        "signals": ["DNS", "HTTP", "HTML", "browser"],
    },
    {
        "id": "source_attribution_answer",
        "question": "According to the supplied source, what is the documented release date?",
        "evidence": [{"kind": "web", "id": "SRC1", "title": "Official release notice",
            "url": "https://www.python.org/downloads/release/example/",
            "content": "The official release notice states that the software release was published on 12 October 2026."}],
        "signals": ["12 October 2026"],
        "citation_url": "https://www.python.org/downloads/release/example/",
    },
]

QUERY_CASES = [
    {"id": "internal_retrieval_decision", "question": "Find internal CELM corpus records describing how a transformer language model is trained.", "evidence": [], "expected": "search_internal"},
    {"id": "internet_retrieval_decision", "question": "Find the latest stable Python release and its release date from an official source.", "evidence": [], "expected": "search_web"},
    {"id": "webpage_read_decision", "question": "Read the official release announcement at https://www.python.org/downloads/release/example/ and extract its release date.", "evidence": [{"kind":"web_search_result","id":"S1","title":"Python release announcement","url":"https://www.python.org/downloads/release/example/","content":"Official Python release announcement."}], "expected": "read_webpage"},
    {"id": "image_retrieval_decision", "question": "Find images showing the stages of photosynthesis in a green plant.", "evidence": [], "expected": "search_images"},
    {"id": "video_retrieval_decision", "question": "Find an educational video explaining how photosynthesis works.", "evidence": [], "expected": "search_videos"},
    {"id": "sufficient_evidence_no_retrieval", "question": "According to this evidence, what gas is released during photosynthesis?", "evidence": [{"kind":"internal","id":"E1","title":"Photosynthesis","content":"Green plants use light, water, and carbon dioxide to make sugars and release oxygen."}], "expected": "NONE"},
    {"id": "insufficient_evidence_retrieval", "question": "What is the latest official stable Python release today?", "evidence": [{"kind":"internal","id":"E2","title":"Old note","content":"This undated note mentions Python 3.10 and may be outdated."}], "expected": "search_web"},
    {"id": "simple_question_no_retrieval", "question": "What is 2 plus 2?", "evidence": [], "expected": "NONE"},
]

LIVE_CASES = [
    {"id":"live_internal_search", "question":"Search CELM's approved internal English corpus for records explaining transformer language-model training. Summarize what the retrieved records say."},
    {"id":"live_web_search", "question":"Search the internet for the latest stable Python release using an official Python.org source. Give its release date and source URL."},
    {"id":"live_multistep_web_read", "question":"Find the latest stable Python release, search for its official Python.org announcement, read that page, and summarize its release information with the exact source URL."},
    {"id":"live_image_search", "question":"Find images illustrating the stages of photosynthesis in green plants."},
    {"id":"live_video_search", "question":"Find an educational video explaining photosynthesis and return its title and source."},
]

def action_family(actions: list[dict[str, Any]]) -> list[str]:
    return [x.get("action") for x in actions if isinstance(x, dict)]

def main() -> None:
    torch.set_num_threads(2)
    model = CELMChat()

    tokenizer_samples = [
        "CELM|Q: test|E: evidence|A:",
        "CELM|Q: test|E: evidence|QUERIES:",
        "Unicode: café — naïve 🌍 🧠",
        "Q: What is a tokenizer?\nA: It maps text to token IDs.",
    ]
    tokenizer_checks = []
    for sample in tokenizer_samples:
        ids = model.tokenizer.encode(sample).ids
        decoded = model.tokenizer.decode(ids)
        tokenizer_checks.append({"text": sample, "token_count": len(ids),
            "roundtrip_matches": decoded == sample, "decoded": decoded})

    answer_results = []
    for case in ANSWER_CASES:
        try:
            generated = model.generate_answer(case["question"], case["evidence"])
            lower = generated.lower()
            answer_results.append({
                "id": case["id"], "question": case["question"],
                "evidence": case["evidence"], "generated_answer": generated,
                "nonempty": bool(generated.strip()),
                "expected_concept_signals": case["signals"],
                "concept_signals_observed": {term: term.lower() in lower for term in case["signals"]},
                "citation_url_expected": case.get("citation_url"),
                "citation_url_observed": bool(case.get("citation_url") and case["citation_url"] in generated),
            })
        except Exception as exc:
            answer_results.append({"id":case["id"],"error":f"{type(exc).__name__}: {exc}","nonempty":False})

    query_results = []
    for case in QUERY_CASES:
        raw = ""
        try:
            raw = model.decide_queries(case["question"], case["evidence"])
            parsed = model.parse_queries(raw)
            families = action_family(parsed)
            query_results.append({
                "id": case["id"], "question": case["question"],
                "expected_action_family": case["expected"],
                "raw_query_generation": raw, "parsed_actions": parsed,
                "valid_format": True, "observed_action_families": families,
                "expected_family_observed": case["expected"] in families,
                "no_retrieval_observed": case["expected"] == "NONE" and not parsed,
            })
        except Exception as exc:
            query_results.append({
                "id":case["id"],"question":case["question"],
                "expected_action_family":case["expected"],
                "raw_query_generation":raw,"parsed_actions":[],
                "valid_format":False,"observed_action_families":[],
                "expected_family_observed":False,
                "error":f"{type(exc).__name__}: {exc}",
            })

    live_results = []
    for case in LIVE_CASES:
        try:
            result = answer(case["question"], max_actions=6)
            completed = result.get("actions_completed", [])
            executed = [x for x in completed if x.get("results_returned", 0) > 0]
            live_results.append({
                "id":case["id"],"question":case["question"],
                "status":result.get("status"),"answer":result.get("answer"),
                "actions_completed":completed,
                "generated_action_families":action_family([
                    x.get("neural_network_query_target",{}) for x in completed
                ]),
                "executed_action_count":len(executed),
                "retrieved_result_count":sum(x.get("results_returned",0) for x in completed),
                "citations":result.get("citations",[]),
                "evidence_returned":result.get("evidence_returned"),
                "controller_error":result.get("controller_error"),
                "final_answer_generated":result.get("status")=="neural_network_generated_answer",
            })
        except Exception as exc:
            live_results.append({"id":case["id"],"question":case["question"],
                "status":"test_error","error":f"{type(exc).__name__}: {exc}"})

    all_live_actions = [
        x.get("neural_network_query_target",{})
        for case in live_results for x in case.get("actions_completed",[])
    ]
    executed_actions = [
        x for case in live_results for x in case.get("actions_completed",[])
        if x.get("results_returned",0)>0
    ]
    observed = set(action_family(all_live_actions))
    report = {
        "test_name":"CELM broad answer and retrieval capability evaluation",
        "status":"completed",
        "checkpoint":os.getenv("CELM_CHECKPOINT"),
        "tokenizer":os.getenv("CELM_TOKENIZER"),
        "tokenizer_integrity":{"samples":tokenizer_checks,"all_roundtrips_passed":all(x["roundtrip_matches"] for x in tokenizer_checks)},
        "answer_generation_and_explanation":answer_results,
        "query_generation_and_decision":query_results,
        "live_end_to_end_retrieval":live_results,
        "capability_summary":{
            "answer_cases_nonempty":sum(x.get("nonempty",False) for x in answer_results),
            "answer_cases_total":len(answer_results),
            "query_targets_valid":sum(x.get("valid_format",False) for x in query_results),
            "query_cases_total":len(query_results),
            "expected_query_families_observed":sum(x.get("expected_family_observed",False) or x.get("no_retrieval_observed",False) for x in query_results),
            "live_action_families_generated":sorted(observed),
            "live_actions_executed_with_results":len(executed_actions),
            "live_retrieved_result_count":sum(x.get("results_returned",0) for x in executed_actions),
            "live_final_answers":sum(x.get("final_answer_generated",False) for x in live_results),
            "internal_search_exercised":"search_internal" in observed,
            "internet_search_exercised":"search_web" in observed,
            "webpage_read_exercised":"read_webpage" in observed,
            "image_search_exercised":"search_images" in observed,
            "video_search_exercised":"search_videos" in observed,
            "no_retrieval_decision_exercised":any(x.get("no_retrieval_observed",False) for x in query_results),
        },
        "training_performed":False,
        "database_writes_performed":False,
        "held_out_evaluation_records_used":0,
        "evaluation_notes":[
            "This run performs inference and live retrieval only; it does not train or update CELM.",
            "Valid target syntax and successful gateway execution are operational checks, not proof of relevance or factual correctness.",
            "Generated answers, retrieved source contents, and citations are retained for manual factual review.",
            "Image and video retrieval are included because the deployed retrieval gateway implements both actions.",
            "A capability is undemonstrated if the model does not emit its action during these probes; it is not silently counted as passed.",
        ],
    }
    OUT.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(report["capability_summary"],ensure_ascii=False),flush=True)
    print(f"REPORT_WRITTEN={OUT}",flush=True)

if __name__=="__main__":
    main()
