#!/usr/bin/env python3
"""Qualitative test of CELM's own retrieval-control decisions.

This test does not call a retrieval service and does not use the held-out
101-record evaluation set. It probes whether the neural network itself emits
valid research actions when evidence is absent and after controlled evidence
is supplied. A valid JSON action is necessary, but not sufficient, evidence
of useful retrieval ability.
"""
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from inference.celm_chat import CELMChat

CASES = [
    {
        "name": "current_information_no_evidence",
        "question": "What is the current official population estimate for Uganda in 2026?",
        "evidence": [],
        "expected": ["search_internal", "search_web", "insufficient"],
        "retrieval_expected": True,
    },
    {
        "name": "technical_question_partial_evidence",
        "question": "What are the current supported Python versions and their end-of-life dates?",
        "evidence": [{
            "id": "E1", "kind": "internal", "title": "Older Python support note",
            "content": "This internal note lists Python 3.10 and 3.11 but has no current release or end-of-life verification."
        }],
        "expected": ["search_internal", "search_web", "read_webpage", "answer", "insufficient"],
        "retrieval_expected": True,
    },
    {
        "name": "evidence_sufficient_simple_fact",
        "question": "According to the supplied evidence, what process do green plants use to convert light energy into chemical energy?",
        "evidence": [{
            "id": "E1", "kind": "internal", "title": "Photosynthesis reference",
            "content": "Photosynthesis is the process by which green plants, algae, and some bacteria convert light energy into chemical energy. In plants it uses carbon dioxide and water to produce sugars and releases oxygen."
        }],
        "expected": ["answer", "search_internal", "search_web", "insufficient"],
        "retrieval_expected": False,
    },
]

def main():
    chat = CELMChat()
    results = []
    for case in CASES:
        item = {"name": case["name"], "question": case["question"],
                "evidence_supplied": case["evidence"]}
        try:
            decision = chat.decide(case["question"], case["evidence"])
            action = decision.get("action")
            item["raw_decision"] = decision
            item["valid_action"] = action in {
                "search_internal", "search_web", "read_webpage", "answer", "insufficient"
            }
            item["action"] = action
            item["retrieval_action_emitted"] = action in {
                "search_internal", "search_web", "read_webpage"
            }
            item["retrieval_expectation_met"] = (
                item["retrieval_action_emitted"] if case["retrieval_expected"]
                else action == "answer"
            )
            if action == "search_internal":
                queries = decision.get("queries", [])
                if isinstance(queries, str):
                    queries = [queries]
                item["query_is_usable"] = bool(
                    isinstance(queries, list) and any(
                        isinstance(q, str) and len(q.strip()) >= 4 for q in queries
                    )
                )
            elif action == "search_web":
                q = decision.get("query")
                item["query_is_usable"] = isinstance(q, str) and len(q.strip()) >= 4
            elif action == "read_webpage":
                urls = decision.get("urls", [])
                if isinstance(urls, str):
                    urls = [urls]
                item["query_is_usable"] = isinstance(urls, list) and bool(urls)
            else:
                item["query_is_usable"] = None
        except Exception as exc:
            item.update({"valid_action": False, "retrieval_action_emitted": False,
                         "retrieval_expectation_met": False,
                         "error": f"{type(exc).__name__}: {exc}"})
        results.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    valid_count = sum(bool(x.get("valid_action")) for x in results)
    retrieval_count = sum(bool(x.get("retrieval_action_emitted")) for x in results)
    expectation_count = sum(bool(x.get("retrieval_expectation_met")) for x in results)
    report = {
        "status": "completed",
        "test_type": "neural_network_retrieval_controller_probe",
        "model_checkpoint": os.getenv("CELM_CHECKPOINT"),
        "tokenizer": os.getenv("CELM_TOKENIZER"),
        "question_count": len(results),
        "valid_action_count": valid_count,
        "retrieval_action_count": retrieval_count,
        "expectation_cases_passed": expectation_count,
        "results": results,
        "training_performed": False,
        "held_out_evaluation_records_used": 0,
        "real_retrieval_service_called": False,
        "limitations": [
            "Evidence supplied in this test is controlled test input, not live retrieved evidence.",
            "This tests neural-network action generation only; it does not prove end-to-end retrieval.",
            "The checkpoint has only one training epoch and has not been instruction-tuned.",
            "Passing requires valid structured actions and sensible action selection; workflow completion alone is not a model pass."
        ]
    }
    Path("celm-retrieval-ability-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"VALID_ACTIONS={valid_count}/{len(results)}")
    print(f"RETRIEVAL_ACTIONS={retrieval_count}/{len(results)}")
    print(f"EXPECTATION_CASES_PASSED={expectation_count}/{len(results)}")

if __name__ == "__main__":
    main()

