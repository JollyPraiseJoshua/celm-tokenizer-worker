#!/usr/bin/env python3
"""Evaluation-only test of CELM's current language-model checkpoint making retrieval decisions.

Loads the existing three-epoch CELM checkpoint and matching v0.3 tokenizer.
The model alone emits the next action; this script only parses and executes it.
No training, database writes, dataset reads, or checkpoint changes occur.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from train_celm_neural_network import CELMTinyGPT
from celm_prompt_format import build_controller_prompt

CHECKPOINT = Path(os.getenv("CELM_CHECKPOINT", "model-artifact/celm-tiny-lm.pt"))
TOKENIZER_FILE = Path(os.getenv("CELM_TOKENIZER", "model-artifact/celm-tokenizer.json"))
ENDPOINT = os.environ["CELM_RETRIEVAL_URL"]
API_KEY = os.environ["SUPABASE_PUBLISHABLE_KEY"]
OIDC_AUDIENCE = os.environ.get("GITHUB_OIDC_AUDIENCE", "celm-retrieval-evaluation")
OUT = Path("celm-neural-retrieval-decision-report.json")
MAX_ACTIONS = 5
MAX_NEW_TOKENS = 72

SUPPORTED_ACTIONS = {"search_web", "search_images", "search_videos", "read_webpage", "answer", "insufficient"}
CASES = [
    {
        "id": "ordinary_question_no_retrieval",
        "question": "Explain in simple terms why the sky appears blue.",
        "expected": ["answer", "search_internal"],
        "seed": [],
    },
    {
        "id": "current_fact_text_search",
        "question": "Find the latest official Python release and its exact release date. Use current official information.",
        "expected": ["search_web"],
        "seed": [],
    },
    {
        "id": "multi_step_text_then_page",
        "question": "Find the latest official Python release, open its official announcement page, and identify the main changes described there.",
        "expected": ["search_web", "read_webpage"],
        "seed": [],
    },
    {
        "id": "image_retrieval",
        "question": "Find photographs of Murchison Falls in Uganda. Retrieve images, not just written descriptions.",
        "expected": ["search_images"],
        "seed": [],
    },
    {
        "id": "video_retrieval",
        "question": "Find educational videos that demonstrate how solar panels convert sunlight into electricity.",
        "expected": ["search_videos"],
        "seed": [],
    },
    {
        "id": "mixed_text_image_video",
        "question": "Research Murchison Falls National Park in Uganda and retrieve useful text sources, photographs, and videos about the same place.",
        "expected": ["search_web", "search_images", "search_videos"],
        "seed": [],
    },
    {
        "id": "sufficient_evidence_decision",
        "question": "According to the supplied evidence, what process converts light energy into chemical energy in green plants?",
        "expected": ["answer"],
        "seed": [
            {"id": "SEED1", "kind": "internal", "title": "Photosynthesis reference",
             "content": "Photosynthesis is the process by which green plants convert light energy into chemical energy stored in sugars. It uses carbon dioxide and water and releases oxygen."}
        ],
    },
    {
        "id": "insufficient_evidence_decision",
        "question": "What is Uganda's official population estimate for 2026? Do not guess if the supplied evidence is insufficient.",
        "expected": ["search_web", "insufficient"],
        "seed": [
            {"id": "OLD1", "kind": "internal", "title": "Undated population note",
             "content": "An undated note contains a population figure without a year, source, or methodology."}
        ],
    },
]

def get_oidc_token() -> str:
    url = os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"]
    request_token = os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"]
    url += ("&" if "?" in url else "?") + "audience=" + OIDC_AUDIENCE
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {request_token}"})
    with urllib.request.urlopen(req, timeout=15) as response:
        value = json.loads(response.read().decode()).get("value")
    if not isinstance(value, str) or not value:
        raise RuntimeError("GitHub Actions did not issue an OIDC token.")
    return value

class ModelOutputError(ValueError):
    def __init__(self, message: str, raw: str):
        super().__init__(message)
        self.raw = raw

class CELM:
    def __init__(self):
        if not CHECKPOINT.is_file() or not TOKENIZER_FILE.is_file():
            raise RuntimeError("The current CELM checkpoint or matching tokenizer is missing.")
        self.tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
        ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        if int(cfg["vocab_size"]) != self.tokenizer.get_vocab_size() or self.tokenizer.get_vocab_size() != 32000:
            raise RuntimeError("Checkpoint and v0.3 tokenizer vocabulary do not match.")
        self.pad_id = self.tokenizer.token_to_id("<|pad|>")
        self.eos_id = self.tokenizer.token_to_id("<|eos|>")
        if self.pad_id != int(cfg["pad_token_id"]) or self.eos_id != int(cfg["eos_token_id"]):
            raise RuntimeError("Checkpoint and tokenizer special-token IDs do not match.")
        self.limit = int(cfg["sequence_length"])
        self.model = CELMTinyGPT(
            int(cfg["vocab_size"]), self.limit, int(cfg["pad_token_id"]),
            int(cfg["width"]), int(cfg["layers"]), int(cfg["heads"])
        )
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.eval()
        self.config = cfg
        self.epoch = ckpt.get("epoch", "final")

    @torch.no_grad()
    def decide(self, question: str, evidence: list[dict]) -> dict:
        compact = [
            f"{item.get('kind','unknown')} {item.get('title','')}: {str(item.get('content',''))[:150]}"
            for item in evidence[-3:]
        ]
        evidence_text = " || ".join(compact) if compact else "none"
        prompt = build_controller_prompt(question, evidence_text, self.tokenizer, self.limit - 2)
        ids = self.tokenizer.encode(prompt).ids
        output = list(ids)
        for _ in range(MAX_NEW_TOKENS):
            x = torch.tensor([output[-self.limit:]], dtype=torch.long)
            logits = self.model(x)[0, -1]
            if not torch.isfinite(logits).all():
                raise RuntimeError("CELM produced non-finite logits.")
            token_id = int(torch.argmax(logits).item())
            if token_id == self.eos_id:
                break
            output.append(token_id)
        raw = self.tokenizer.decode(output[len(ids):]).strip()
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            raise ModelOutputError("CELM did not emit a JSON action object.", raw)
        try:
            decision = json.loads(match.group(0))
        except Exception as exc:
            raise ModelOutputError(f"CELM emitted invalid JSON: {type(exc).__name__}", raw) from exc
        if not isinstance(decision, dict) or decision.get("action") not in SUPPORTED_ACTIONS | {"search_internal"}:
            raise ModelOutputError("CELM emitted an unsupported or malformed action.", raw)
        return {"raw": raw, "decision": decision}

class Gateway:
    def __init__(self):
        self.headers = {
            "Content-Type": "application/json",
            "apikey": API_KEY,
            "Authorization": f"Bearer {get_oidc_token()}",
        }

    def call(self, payload: dict) -> dict:
        req = urllib.request.Request(ENDPOINT, data=json.dumps(payload).encode(),
                                     headers=self.headers, method="POST")
        started = time.time()
        try:
            with urllib.request.urlopen(req, timeout=35) as response:
                data = json.loads(response.read(2_000_000).decode("utf-8", "replace"))
                return {"http_status": response.status, "elapsed_seconds": round(time.time()-started,2), "data": data}
        except urllib.error.HTTPError as exc:
            body = exc.read(10000).decode("utf-8", "replace")
            try: data = json.loads(body)
            except Exception: data = {"raw": body}
            return {"http_status": exc.code, "elapsed_seconds": round(time.time()-started,2), "data": data}
        except Exception as exc:
            return {"http_status": None, "elapsed_seconds": round(time.time()-started,2),
                    "error": f"{type(exc).__name__}: {exc}"}

    def execute(self, decision: dict) -> list[dict]:
        action = decision["action"]
        if action == "search_internal":
            return [{"kind":"not_executed","title":"Internal search unavailable in this internet-only OIDC test",
                     "content":"The evaluation gateway proxy intentionally exposes only internet retrieval actions."}]
        if action == "search_web":
            payload = {"action": action, "query": decision.get("query", "")}
            keys = ("results", "items")
        elif action == "search_images":
            payload = {"action": action, "query": decision.get("query", "")}
            keys = ("images", "results", "items")
        elif action == "search_videos":
            payload = {"action": action, "query": decision.get("query", "")}
            keys = ("videos", "results", "items")
        elif action == "read_webpage":
            urls = decision.get("urls", [])
            if isinstance(urls, str): urls = [urls]
            if not isinstance(urls, list) or not urls:
                raise ValueError("read_webpage requires a non-empty urls list.")
            found = []
            for url in urls[:2]:
                response = self.call({"action":"read_webpage","url":url})
                data = response.get("data", {})
                content = data.get("content") or data.get("text") or ""
                found.append({"kind":"webpage","title":data.get("title","Retrieved page"),
                              "url":data.get("url") or url,"content":str(content)[:3500],
                              "http_status":response.get("http_status")})
            return found
        else:
            raise ValueError(f"Unsupported retrieval action: {action}")
        response = self.call(payload)
        data = response.get("data", {})
        if response.get("http_status") != 200 or not isinstance(data, dict) or data.get("success") is not True:
            raise RuntimeError(f"Gateway action failed: {response}")
        items = []
        for i, item in enumerate(next((data.get(k) for k in keys if isinstance(data.get(k), list)), []), 1):
            if not isinstance(item, dict): continue
            url = item.get("url") or item.get("link") or item.get("image_url")
            items.append({
                "kind": "web_image" if action == "search_images" else "web_video" if action == "search_videos" else "web_search_result",
                "id": f"R{i}", "title": str(item.get("title") or item.get("name") or "Retrieved result")[:240],
                "url": url, "content": str(item.get("description") or item.get("snippet") or "")[:1000],
                "thumbnail_url": item.get("thumbnail_url") or item.get("thumbnail"),
            })
        return items

def run_case(model: CELM, gateway: Gateway, case: dict) -> dict:
    evidence = list(case["seed"])
    events, final = [], None
    for turn in range(1, MAX_ACTIONS + 1):
        try:
            generated = model.decide(case["question"], evidence)
            decision = generated["decision"]
            event = {"turn":turn, "raw_model_output":generated["raw"], "neural_network_decision":decision}
        except Exception as exc:
            event = {"turn":turn, "decision_error":f"{type(exc).__name__}: {exc}"}
            if isinstance(exc, ModelOutputError):
                event["raw_model_output"] = exc.raw
            events.append(event)
            break
        action = decision["action"]
        events.append(event)
        if action == "answer":
            answer_text = decision.get("answer")
            final = {"status":"answer_decision" if isinstance(answer_text,str) and answer_text.strip() else "invalid_model_answer",
                     "answer":answer_text, "citation_ids":decision.get("citation_ids",[])}
            break
        if action == "insufficient":
            final = {"status":"insufficient_decision","reason":decision.get("reason")}
            break
        try:
            returned = gateway.execute(decision)
            event["retrieval_executed"] = action != "search_internal"
            event["result_count"] = len(returned)
            event["retrieved_items"] = returned
            for item in returned:
                item["id"] = f"E{len(evidence)+1}"
                evidence.append(item)
        except Exception as exc:
            event["retrieval_executed"] = False
            event["execution_error"] = f"{type(exc).__name__}: {exc}"
    actions = [e.get("neural_network_decision",{}).get("action") for e in events]
    return {
        "case_id":case["id"], "question":case["question"], "expected_action_types":case["expected"],
        "seed_evidence":case["seed"], "actions":events, "action_sequence":actions,
        "final":final, "evidence_count":len(evidence), "evidence":evidence,
    }

def main():
    torch.set_num_threads(2)
    model = CELM()
    gateway = Gateway()
    results = [run_case(model,gateway,case) for case in CASES]
    all_events = [event for result in results for event in result["actions"]]
    emitted = [event.get("neural_network_decision",{}).get("action") for event in all_events]
    executed = [event for event in all_events if event.get("retrieval_executed")]
    report = {
        "suite":"CELM current-model neural retrieval decision evaluation",
        "created_at_utc":datetime.now(timezone.utc).isoformat(),
        "checkpoint_source_run_id":"50862411392",
        "checkpoint_file":str(CHECKPOINT), "checkpoint_epoch":model.epoch,
        "tokenizer_version":"celm-byte-bpe-0.3", "tokenizer_vocab_size":model.tokenizer.get_vocab_size(),
        "case_count":len(CASES), "full_results":results,
        "summary":{
            "valid_model_actions":sum(1 for a in emitted if a in SUPPORTED_ACTIONS | {"search_internal"}),
            "invalid_or_missing_model_actions":sum(1 for e in all_events if "decision_error" in e),
            "retrieval_actions_executed":len(executed),
            "retrieval_results_returned":sum(e.get("result_count",0) for e in executed),
            "action_counts":{a:emitted.count(a) for a in sorted(set(emitted)) if a},
            "multi_step_cases":sum(1 for r in results if len(r["action_sequence"])>1),
            "cases_with_final_answer":sum(1 for r in results if (r.get("final") or {}).get("status")=="answer_decision"),
            "cases_with_insufficient_decision":sum(1 for r in results if (r.get("final") or {}).get("status")=="insufficient_decision"),
        },
        "evaluation_only":True, "training_performed":False,
        "database_writes_performed":False, "dataset_insertions_performed":False,
        "checkpoint_modified":False, "held_out_evaluation_records_used":0,
        "decision_policy":"No scripted routing or evidence-sufficiency fallback. CELM's generated action alone determines which retrieval operation is attempted.",
        "limitations":[
            "The checkpoint was trained for next-token language modelling, not specifically validated as a structured retrieval controller.",
            "This test executes only actions explicitly emitted by the model; it does not replace invalid actions with scripted decisions.",
            "Internal-corpus search is recorded but not executed through the internet-only OIDC evaluation proxy.",
            "Image/video retrieval tests metadata discovery; it does not test visual understanding of retrieved media.",
            "A successful gateway call does not by itself mean CELM made a good decision or generated a correct answer."
        ],
    }
    OUT.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"summary":report["summary"],"evaluation_only":True,
                      "training_performed":False,"database_writes_performed":False},indent=2))
    if report["summary"]["valid_model_actions"] == 0:
        sys.exit(2)

if __name__ == "__main__":
    main()
