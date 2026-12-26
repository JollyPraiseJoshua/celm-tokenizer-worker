#!/usr/bin/env python3
"""Live internet-retrieval test of the current CELM neural-network checkpoint.

Uses the exact v0.3 checkpoint/tokenizer pair and the real Supabase retrieval
gateway. The neural network chooses every next action; this runner only
executes the emitted action and records returned evidence. No training or DB
writes occur, and no held-out evaluation examples are loaded.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
from inference.celm_chat import CELMChat, RetrievalClient

OUT = Path("celm-live-internet-retrieval-report.json")
CASES = [
    {
        "id": "python_latest_release",
        "question": "Search the internet and use an official Python.org source to identify the latest stable Python release and its exact release date. Give the source URL.",
        "must_use_web": True,
    },
    {
        "id": "uganda_population_2026",
        "question": "Find the latest official estimate of Uganda's population available as of December 2026. Identify the publishing organization, estimate year, figure and exact source URL. If no 2026 estimate is available, say so rather than guessing.",
        "must_use_web": True,
    },
    {
        "id": "supabase_latest_release",
        "question": "Search the internet for the latest official Supabase platform release or changelog entry. Read the official source and summarize the main change with its date and URL.",
        "must_use_web": True,
    },
    {
        "id": "multi_step_python_changes",
        "question": "Find the latest stable Python release, open its official release announcement, and explain the important changes described there. Cite the official page URL.",
        "must_use_web": True,
    },
]

def main():
    model = CELMChat()
    gateway = RetrievalClient()
    results = []
    for case in CASES:
        evidence = []
        actions = []
        final = None
        for turn in range(6):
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
            try:
                returned = gateway.execute(decision)
                event["retrieval_executed"] = True
                event["returned_count"] = len(returned)
                event["retrieved_sources"] = returned
                known = {(x.get("kind"), x.get("url"), x.get("title")) for x in evidence}
                for item in returned:
                    key = (item.get("kind"), item.get("url"), item.get("title"))
                    if key not in known:
                        item["id"] = f"E{len(evidence) + 1}"
                        evidence.append(item)
                        known.add(key)
            except Exception as exc:
                event["retrieval_executed"] = False
                event["execution_error"] = f"{type(exc).__name__}: {exc}"
        web_searches = [
            a for a in actions
            if a.get("neural_network_decision", {}).get("action") == "search_web"
            and a.get("retrieval_executed") is True
        ]
        page_reads = [
            a for a in actions
            if a.get("neural_network_decision", {}).get("action") == "read_webpage"
            and a.get("retrieval_executed") is True
        ]
        results.append({
            "case_id": case["id"],
            "question": case["question"],
            "actions": actions,
            "final": final,
            "evidence_count": len(evidence),
            "evidence": evidence,
            "web_search_calls_executed": len(web_searches),
            "webpage_reads_executed": len(page_reads),
            "internet_retrieval_pass": bool(web_searches) and bool(evidence),
            "multi_step_reading_observed": bool(web_searches and page_reads),
        })
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)

    report = {
        "test_name": "CELM live internet retrieval test",
        "status": "completed",
        "checkpoint": os.getenv("CELM_CHECKPOINT"),
        "tokenizer": os.getenv("CELM_TOKENIZER"),
        "case_count": len(results),
        "internet_retrieval_cases_passed": sum(x["internet_retrieval_pass"] for x in results),
        "multi_step_cases_observed": sum(x["multi_step_reading_observed"] for x in results),
        "results": results,
        "training_performed": False,
        "database_writes_performed": False,
        "held_out_evaluation_records_used": 0,
        "note": "A retrieval pass means the network selected a web search and the live gateway returned evidence. It does not by itself certify answer factuality; inspect the recorded sources and answers.",
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("results",)}, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
