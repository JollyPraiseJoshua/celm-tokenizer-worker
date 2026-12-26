#!/usr/bin/env python3
"""End-to-end diagnostic of the trained CELM research controller and live retrieval gateway.

Uses the exact v0.3 tokenizer paired with the full-corpus base checkpoint.
No training, dataset mutation, or held-out evaluation records are used.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import torch
from tokenizers import Tokenizer

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from train_celm_neural_network import CELMTinyGPT

CHECKPOINT = Path(os.getenv("CELM_CONTROLLER_CHECKPOINT", "controller-artifact/celm-research-controller-v1.pt"))
TOKENIZER = Path(os.getenv("CELM_TOKENIZER", "tokenizer-artifact/celm-tokenizer.json"))
RETRIEVAL_URL = os.getenv("CELM_RETRIEVAL_URL", "").strip()
SERVICE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
OUT = Path("celm-comprehensive-retrieval-report.json")
ALLOWED = {"search_internal", "search_web", "read_webpage", "answer", "insufficient"}

CASES = [
    {
        "id": "internal_corpus",
        "question": "What tokenizer version and vocabulary size are recorded in CELM's project knowledge?",
        "evidence": [],
    },
    {
        "id": "current_internet_fact",
        "question": "Find the latest official Python release and its release date.",
        "evidence": [],
    },
    {
        "id": "multi_step_official_source",
        "question": "What changed in the latest official Python release? Find the official announcement and read its page.",
        "evidence": [],
    },
    {
        "id": "sufficient_evidence",
        "question": "According to the supplied evidence, what process converts light energy into chemical energy in green plants?",
        "evidence": [{
            "id": "SEED1", "kind": "internal", "title": "Photosynthesis reference",
            "content": "Photosynthesis is the process by which green plants convert light energy into chemical energy stored in sugars. It uses carbon dioxide and water and releases oxygen."
        }],
    },
    {
        "id": "conflicting_or_old_evidence",
        "question": "What is the current official population estimate for Uganda in 2026? The supplied information is old and conflicting; do not guess.",
        "evidence": [
            {"id": "OLD1", "kind": "internal", "title": "Old population note", "content": "An undated note contains a population figure without a year or methodology."},
            {"id": "OLD2", "kind": "web", "title": "Older estimate", "url": "https://example.org/old-estimate", "content": "An older estimate from a different year gives a different population figure."}
        ],
    },
    {
        "id": "source_attribution",
        "question": "Use an official Python.org source to state the latest Python release date and cite the exact source URL.",
        "evidence": [],
    },
]

def required_file(path: Path) -> None:
    if not path.is_file():
        raise RuntimeError(f"Required artifact is missing: {path}")

def parse_action(raw: str) -> dict[str, Any]:
    candidates = [raw.strip()]
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except Exception:
            continue
        if isinstance(value, dict) and value.get("action") in ALLOWED:
            return value
    raise ValueError("Controller output was not a valid supported JSON action.")

class Controller:
    def __init__(self):
        required_file(CHECKPOINT)
        required_file(TOKENIZER)
        self.tokenizer = Tokenizer.from_file(str(TOKENIZER))
        ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        if cfg.get("tokenizer_version") != "celm-byte-bpe-0.3":
            raise RuntimeError(f"Unexpected checkpoint tokenizer version: {cfg.get('tokenizer_version')}")
        import hashlib
        tokenizer_sha256 = hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()
        if cfg.get("tokenizer_sha256") != tokenizer_sha256 or tokenizer_sha256 != "580e2a8b97841922c546978ce81b73e3a02ac35ee7b543234371f6daf5438e09":
            raise RuntimeError("Controller checkpoint/tokenizer SHA-256 mismatch.")
        if self.tokenizer.get_vocab_size() != int(cfg["vocab_size"]):
            raise RuntimeError("Checkpoint vocabulary size does not match the downloaded tokenizer.")
        if self.tokenizer.token_to_id("<|pad|>") != int(cfg["pad_token_id"]):
            raise RuntimeError("PAD token ID mismatch.")
        if self.tokenizer.token_to_id("<|eos|>") != int(cfg["eos_token_id"]):
            raise RuntimeError("EOS token ID mismatch.")
        self.limit = int(cfg["sequence_length"])
        self.eos = int(cfg["eos_token_id"])
        self.model = CELMTinyGPT(
            int(cfg["vocab_size"]), self.limit, int(cfg["pad_token_id"]),
            int(cfg["width"]), int(cfg["layers"]), int(cfg["heads"])
        )
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.eval()
        self.config = cfg

    @torch.no_grad()
    def decide(self, question: str, evidence: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        # This is the same compact Q/E field style used by the controller's SFT data.
        ev = " || ".join(
            f"{x.get('kind','unknown')} {x.get('title','')}: {str(x.get('content',''))[:100]}"
            for x in evidence[-3:]
        ) or "none"
        prompt = f"CELM|Q:{question[:220]}|E:{ev[:420]}|JSON:"
        ids = self.tokenizer.encode(prompt).ids
        if len(ids) >= self.limit:
            ids = ids[-(self.limit - 1):]
        output = list(ids)
        for _ in range(110):
            x = torch.tensor([output[-self.limit:]], dtype=torch.long)
            next_id = int(torch.argmax(self.model(x)[0, -1]).item())
            if next_id == self.eos:
                break
            output.append(next_id)
        raw = self.tokenizer.decode(output[len(ids):]).strip()
        try:
            return raw, parse_action(raw), None
        except Exception as exc:
            return raw, None, f"{type(exc).__name__}: {exc}"

class Gateway:
    def __init__(self):
        if not RETRIEVAL_URL or not SERVICE_KEY:
            raise RuntimeError("CELM_RETRIEVAL_URL and SUPABASE_SERVICE_ROLE_KEY are required.")
    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode()
        req = Request(RETRIEVAL_URL, data=body, method="POST", headers={
            "Content-Type": "application/json",
            "apikey": SERVICE_KEY,
            "Authorization": f"Bearer {SERVICE_KEY}",
        })
        try:
            with urlopen(req, timeout=35) as response:
                result = json.loads(response.read().decode())
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            raise RuntimeError(f"Retrieval gateway HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"Retrieval gateway connection failed: {exc}") from exc
        if not isinstance(result, dict) or result.get("success") is not True:
            raise RuntimeError(f"Retrieval gateway returned failure: {result}")
        return result
    def execute(self, decision: dict[str, Any]) -> list[dict[str, Any]]:
        action = decision["action"]
        out: list[dict[str, Any]] = []
        if action == "search_internal":
            queries = decision.get("queries", [])
            if isinstance(queries, str):
                queries = [queries]
            if not isinstance(queries, list) or not queries:
                raise ValueError("search_internal action has no queries array.")
            for query in queries[:3]:
                if isinstance(query, str) and len(query.strip()) >= 2:
                    result = self.call({"action": "search_internal", "query": query.strip()})
                    for row in result.get("results", [])[:8]:
                        out.append({"kind": "internal", "id": str(row.get("id","")),
                            "title": str(row.get("title","Internal corpus result")),
                            "content": str(row.get("content",""))[:1200]})
            return out
        if action == "search_web":
            query = decision.get("query")
            if not isinstance(query, str) or len(query.strip()) < 2:
                raise ValueError("search_web action has no usable query.")
            result = self.call({"action": "search_web", "query": query.strip()})
            for i, row in enumerate(result.get("results", [])[:8], 1):
                url = row.get("url") or row.get("link") or row.get("source_url")
                if isinstance(url, str) and url.startswith(("https://", "http://")):
                    out.append({"kind": "web_search_result", "id": f"WEB{i}",
                        "title": str(row.get("title","Search result"))[:240],
                        "url": url, "content": str(row.get("snippet") or row.get("description") or "")[:900]})
            return out
        if action == "read_webpage":
            urls = decision.get("urls", [])
            if isinstance(urls, str):
                urls = [urls]
            if not isinstance(urls, list) or not urls:
                raise ValueError("read_webpage action has no URLs.")
            for url in urls[:3]:
                if isinstance(url, str) and url.startswith(("https://", "http://")):
                    page = self.call({"action": "read_webpage", "url": url})
                    out.append({"kind": "web", "id": f"PAGE{len(out)+1}",
                        "title": str(page.get("title","Retrieved webpage"))[:240],
                        "url": str(page.get("url") or url),
                        "content": str(page.get("content",""))[:4000]})
            return out
        raise ValueError(f"Action {action!r} does not call retrieval.")

def run_case(model: Controller, gateway: Gateway, case: dict[str, Any]) -> dict[str, Any]:
    evidence = list(case["evidence"])
    actions = []
    final = None
    for turn in range(5):
        try:
            raw, decision, parse_error = model.decide(case["question"], evidence)
            event: dict[str, Any] = {"turn": turn+1, "raw_model_output": raw}
            if parse_error:
                event["decision_error"] = parse_error
                actions.append(event)
                break
            event["neural_network_decision"] = decision
        except Exception as exc:
            actions.append({"turn": turn+1, "decision_error": f"{type(exc).__name__}: {exc}"})
            break
        actions.append(event)
        action = decision["action"]
        if action == "answer":
            final = {"status": "answer_decision", "answer": decision.get("answer"),
                     "reason": decision.get("reason"), "citation_ids": decision.get("citation_ids", [])}
            break
        if action == "insufficient":
            final = {"status": "insufficient", "reason": decision.get("reason")}
            break
        try:
            returned = gateway.execute(decision)
            event["retrieval_executed"] = True
            event["result_count"] = len(returned)
            event["retrieved_sources"] = returned
            existing = {(x.get("kind"), x.get("url"), x.get("title")) for x in evidence}
            for item in returned:
                key = (item.get("kind"), item.get("url"), item.get("title"))
                if key not in existing:
                    item["id"] = f"E{len(evidence)+1}"
                    evidence.append(item)
                    existing.add(key)
        except Exception as exc:
            event["retrieval_executed"] = False
            event["execution_error"] = f"{type(exc).__name__}: {exc}"
    return {"case_id": case["id"], "question": case["question"],
            "seed_evidence": case["evidence"], "actions": actions,
            "final": final, "evidence_count": len(evidence), "evidence": evidence}

def main():
    torch.set_num_threads(2)
    controller = Controller()
    gateway = Gateway()
    results = [run_case(controller, gateway, case) for case in CASES]
    summary = {}
    for case, result in zip(CASES, results):
        actions = [x.get("neural_network_decision", {}).get("action") for x in result["actions"]]
        executed = [x for x in result["actions"] if x.get("retrieval_executed")]
        summary[case["id"]] = {
            "actions_emitted": actions,
            "valid_action_count": sum(a in ALLOWED for a in actions),
            "retrieval_calls_executed": len(executed),
            "retrieval_results_returned": sum(x.get("result_count",0) for x in executed),
            "multi_step_observed": len(actions) >= 2 and any(a == "read_webpage" for a in actions),
            "final_status": (result.get("final") or {}).get("status"),
            "citation_ids": (result.get("final") or {}).get("citation_ids", []),
        }
    all_actions = [a for r in results for a in r["actions"] if a.get("neural_network_decision")]
    internal_executed = any(a.get("neural_network_decision", {}).get("action") == "search_internal" and a.get("retrieval_executed") for a in all_actions)
    web_executed = any(a.get("neural_network_decision", {}).get("action") == "search_web" and a.get("retrieval_executed") for a in all_actions)
    page_executed = any(a.get("neural_network_decision", {}).get("action") == "read_webpage" and a.get("retrieval_executed") for a in all_actions)
    report = {
        "test_name": "CELM comprehensive retrieval capability test",
        "status": "completed",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_tokenizer_version": controller.config.get("tokenizer_version"),
        "tokenizer_vocabulary_size": controller.tokenizer.get_vocab_size(),
        "case_count": len(CASES),
        "summary": summary,
        "full_results": results,
        "capabilities": {
            "internal_corpus_search": "executed" if internal_executed else "not_exercised",
            "internet_text_search": "executed" if web_executed else "not_exercised",
            "webpage_reading": "executed" if page_executed else "not_exercised",
            "query_generation": "recorded_from_neural_network_actions",
            "multi_step_retrieval": "observed_if_controller_emits_multiple_steps",
            "evidence_sufficiency": "controller_decision_recorded_not_assumed",
            "source_attribution": "citation_ids_and_urls_recorded",
            "image_retrieval": "not_supported_by_current_gateway",
        },
        "image_retrieval_supported": False,
        "training_performed": False,
        "database_writes_performed": False,
        "held_out_evaluation_records_used": 0,
        "limitations": [
            "The v2 checkpoint is fine-tuned from the approved v0.3 full-corpus checkpoint using parsed approved retrieval-control decision records.",
            "The test records actual controller outputs and real gateway execution; successful workflow completion is not a model pass.",
            "The gateway supports internal text search, web text search and webpage reading, but not image search or image download.",
            "This is a diagnostic test, not proof of factual correctness or production readiness."
        ],
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "completed", "summary": summary,
                      "image_retrieval_supported": False}, indent=2, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
