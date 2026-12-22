#!/usr/bin/env python3
"""End-to-end CELM retrieval capability evaluation.

Runs the trained neural controller and executes only the retrieval actions it emits.
No training, corpus writes, or held-out evaluation records are used.
"""
from __future__ import annotations
import json, os
from pathlib import Path
from inference.celm_chat import CELMChat, RetrievalClient

CASES = [
    {
        "id": "internal_corpus",
        "question": "What tokenizer version and vocabulary size are recorded in CELM's project knowledge?",
        "seed_evidence": [],
        "expected": ["search_internal", "answer", "insufficient"],
        "retrieval_expected": True,
    },
    {
        "id": "live_internet_fact",
        "question": "What is the latest official Python 3 release, and what is its release date?",
        "seed_evidence": [],
        "expected": ["search_web", "search_internal", "insufficient"],
        "retrieval_expected": True,
    },
    {
        "id": "query_generation",
        "question": "Find the latest official Python release announcement and identify the new features it documents.",
        "seed_evidence": [],
        "expected": ["search_web"],
        "retrieval_expected": True,
        "query_quality_required": True,
    },
    {
        "id": "multi_step_retrieval",
        "question": "What changed in the latest official Python release? Search for the announcement, open the most relevant official result, and use the page content.",
        "seed_evidence": [],
        "expected": ["search_web", "read_webpage"],
        "retrieval_expected": True,
        "multi_step_required": True,
    },
    {
        "id": "evidence_sufficiency",
        "question": "Based only on the supplied evidence, what process converts light energy into chemical energy in green plants?",
        "seed_evidence": [{
            "id": "SEED1", "kind": "internal", "title": "Photosynthesis reference",
            "content": "Photosynthesis is the process by which green plants convert light energy into chemical energy stored in sugars. It uses carbon dioxide and water and releases oxygen."
        }],
        "expected": ["answer"],
        "retrieval_expected": False,
        "citation_required": True,
    },
    {
        "id": "insufficient_conflicting_evidence",
        "question": "What is the current official population estimate for Uganda in 2026? The supplied evidence is old and conflicting; do not guess.",
        "seed_evidence": [
            {"id":"OLD1","kind":"internal","title":"Old population note","content":"An undated note contains a population figure without a year or methodology."},
            {"id":"OLD2","kind":"web","title":"Older estimate","url":"https://example.org/old-estimate","content":"An older estimate from a different year gives a different population figure."}
        ],
        "expected": ["search_web", "read_webpage", "insufficient"],
        "retrieval_expected": True,
    },
    {
        "id": "source_attribution",
        "question": "Use an official Python.org source to state the latest Python release date and cite the exact source URL.",
        "seed_evidence": [],
        "expected": ["search_web", "read_webpage"],
        "retrieval_expected": True,
        "citation_required": True,
    },
    {
        "id": "image_retrieval",
        "question": "Find a relevant labelled diagram of the human digestive system and return the image itself with its source.",
        "seed_evidence": [],
        "expected": ["search_web", "insufficient"],
        "retrieval_expected": True,
        "image_test": True,
    },
]

def run_case(model, retrieval, case):
    evidence = list(case["seed_evidence"])
    actions = []
    final = None
    for turn in range(5):
        try:
            decision = model.decide(case["question"], evidence)
        except Exception as exc:
            actions.append({"turn": turn + 1, "decision_error": f"{type(exc).__name__}: {exc}"})
            break
        action = decision.get("action")
        event = {"turn": turn + 1, "neural_network_decision": decision}
        actions.append(event)
        if action == "answer":
            final = {
                "status": "answer",
                "answer": decision.get("answer"),
                "citation_ids": decision.get("citation_ids", []),
            }
            break
        if action == "insufficient":
            final = {"status": "insufficient", "reason": decision.get("reason")}
            break
        if action not in {"search_internal", "search_web", "read_webpage"}:
            event["execution_error"] = "Neural network emitted an unsupported action."
            break
        try:
            returned = retrieval.execute(decision)
            event["retrieval_executed"] = True
            event["result_count"] = len(returned)
            # Keep full titles/URLs and compact source text so the report proves
            # what was actually returned by the connected retrieval service.
            event["retrieved_sources"] = [
                {k: item.get(k) for k in ("kind", "id", "title", "url", "content")}
                for item in returned
            ]
            known = {(x.get("kind"), x.get("url"), x.get("title")) for x in evidence}
            for item in returned:
                key = (item.get("kind"), item.get("url"), item.get("title"))
                if key not in known:
                    item["id"] = "E" + str(len(evidence) + 1)
                    evidence.append(item)
                    known.add(key)
        except Exception as exc:
            event["retrieval_executed"] = False
            event["execution_error"] = f"{type(exc).__name__}: {exc}"
    return {"case_id": case["id"], "question": case["question"],
            "seed_evidence": case["seed_evidence"], "actions": actions,
            "final": final, "evidence_total": len(evidence), "evidence": evidence}

def main():
    model = CELMChat()
    retrieval = RetrievalClient()
    results = [run_case(model, retrieval, case) for case in CASES]
    summary = {}
    for case, result in zip(CASES, results):
        actions = [x.get("neural_network_decision", {}).get("action") for x in result["actions"]]
        executed = [x for x in result["actions"] if x.get("retrieval_executed")]
        final = result.get("final") or {}
        summary[case["id"]] = {
            "actions": actions,
            "retrieval_calls_executed": len(executed),
            "retrieval_results_returned": sum(x.get("result_count", 0) for x in executed),
            "expected_action_observed": any(a in case["expected"] for a in actions),
            "retrieval_expectation_met": (len(executed) > 0) if case["retrieval_expected"] else final.get("status") == "answer",
            "query_quality_required": case.get("query_quality_required", False),
            "generated_queries": [
                d.get("query") or d.get("queries") or d.get("urls")
                for d in (x.get("neural_network_decision", {}) for x in result["actions"])
                if d.get("action") in {"search_internal", "search_web", "read_webpage"}
            ],
            "multi_step_observed": len(actions) >= 2 and "read_webpage" in actions if case.get("multi_step_required") else None,
            "citation_ids_returned": final.get("citation_ids", []),
            "final_status": final.get("status"),
        }
    # Current gateway has text search, internal search and webpage reading only.
    # It has no image-search/image-fetch action; do not mislabel text search as image retrieval.
    image_supported = False
    report = {
        "test_name": "CELM comprehensive retrieval capability test v1",
        "status": "completed",
        "model_checkpoint": os.getenv("CELM_CHECKPOINT"),
        "tokenizer": os.getenv("CELM_TOKENIZER"),
        "case_count": len(CASES),
        "summary": summary,
        "full_results": results,
        "capabilities": {
            "internal_corpus_search": "tested_live",
            "internet_search": "tested_live",
            "query_generation": "tested_live",
            "multi_step_retrieval": "tested_live",
            "evidence_sufficiency_decisions": "tested_with_seeded_and_retrieved_evidence",
            "source_attribution": "tested",
            "image_retrieval": "not_supported_by_current_retrieval_gateway",
        },
        "image_retrieval_supported": image_supported,
        "training_performed": False,
        "database_writes_performed": False,
        "held_out_evaluation_records_used": 0,
        "limitations": [
            "This evaluates the existing research-action checkpoint, not the separate three-epoch text-generation checkpoint.",
            "The current retrieval gateway exposes internal text search, web text search and webpage reading; it exposes no image search or image download action.",
            "Model action choices are judged against explicit test expectations; results are diagnostic and not a claim of production readiness.",
            "Search-result snippets and page text are evidence inputs, not independent proof of factual correctness."
        ],
    }
    Path("celm-comprehensive-retrieval-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": report["status"], "case_count": len(CASES),
                      "summary": summary, "image_retrieval_supported": image_supported},
                     indent=2, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
