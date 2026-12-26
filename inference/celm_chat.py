#!/usr/bin/env python3
"""CELM neural-network-directed retrieval and evidence evaluation.

Required environment:
  CELM_CHECKPOINT=path/to/celm-neural-network.pt
  CELM_TOKENIZER=path/to/celm-tokenizer.json
  CELM_RETRIEVAL_URL=https://<project>.supabase.co/functions/v1/celm-retrieval
  SUPABASE_ANON_KEY=<publishable-or-legacy-anon-key>
  CELM_USER_ACCESS_TOKEN=<signed-in user's access token>
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import torch
from tokenizers import Tokenizer
from train_celm_neural_network import CELMTinyGPT
from celm_prompt_format import build_answer_prompt, build_query_prompt

EXPECTED_TOKENIZER_VERSION = "celm-byte-bpe-0.3"
EXPECTED_TOKENIZER_SHA256 = "580e2a8b97841922c546978ce81b73e3a02ac35ee7b543234371f6daf5438e09"


def required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value


class RetrievalClient:
    """Executes requests; contains no evidence-sufficiency policy."""
    def __init__(self):
        self.url = required("CELM_RETRIEVAL_URL")
        self.api_key = required("SUPABASE_ANON_KEY")
        self.access_token = required("CELM_USER_ACCESS_TOKEN")

    def call(self, payload: dict) -> dict:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.url, data=body, method="POST",
            headers={
                "Content-Type": "application/json",
                "apikey": self.api_key,
                "Authorization": f"Bearer {self.access_token}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=35) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"CELM retrieval gateway HTTP {exc.code}: {detail}") from exc
        if not isinstance(result, dict) or result.get("success") is not True:
            raise RuntimeError(f"CELM retrieval action failed: {result}")
        return result

    def execute(self, action: dict[str, Any]) -> list[dict[str, Any]]:
        """Execute only retrieval actions implemented by the deployed Edge Function."""
        kind = action["action"]
        returned: list[dict[str, Any]] = []

        if kind == "search_internal":
            queries = action.get("queries", [])
            if isinstance(queries, str):
                queries = [queries]
            if not isinstance(queries, list) or not queries:
                raise ValueError("search_internal requires one or more queries.")
            for query in queries[:3]:
                if not isinstance(query, str) or len(query.strip()) < 2:
                    continue
                result = self.call({"action": "search_internal", "query": query.strip()})
                for item in result.get("results", [])[:8]:
                    returned.append({
                        "kind": "internal",
                        "id": str(item.get("id") or ""),
                        "title": str(item.get("title") or "Internal corpus record"),
                        "content": str(item.get("content") or "")[:1400],
                    })
            return returned

        if kind in {"search_web", "search_images", "search_videos"}:
            query = action.get("query")
            if not isinstance(query, str) or len(query.strip()) < 2:
                raise ValueError(f"{kind} requires a specific query.")
            result = self.call({"action": kind, "query": query.strip()})

            if kind == "search_web":
                for index, item in enumerate(result.get("results", [])[:8], start=1):
                    url = item.get("url") or item.get("link") or item.get("source_url")
                    if isinstance(url, dict):
                        url = url.get("uri")
                    if not isinstance(url, str) or not url.startswith(("https://", "http://")):
                        continue
                    returned.append({
                        "kind": "web_search_result",
                        "id": f"WEB{index}",
                        "title": str(item.get("title") or "Search result")[:250],
                        "url": url,
                        "content": str(item.get("snippet") or item.get("description") or "")[:1000],
                    })
                return returned

            if kind == "search_images":
                for index, item in enumerate(result.get("images", [])[:12], start=1):
                    if not isinstance(item, dict):
                        continue
                    image_url = item.get("url") or item.get("image_url")
                    source_url = item.get("source_url") or item.get("page_url") or item.get("source")
                    if not isinstance(image_url, str) or not image_url.startswith(("https://", "http://")):
                        continue
                    if isinstance(source_url, str) and not source_url.startswith(("https://", "http://")):
                        source_url = None
                    returned.append({
                        "kind": "image",
                        "id": f"IMG{index}",
                        "title": str(item.get("description") or item.get("title") or "Retrieved image")[:250],
                        **({"url": source_url} if source_url else {}),
                        "image_url": image_url,
                        "content": str(item.get("description") or item.get("title") or "")[:800],
                    })
                return returned

            for index, item in enumerate(result.get("videos", [])[:10], start=1):
                if not isinstance(item, dict):
                    continue
                url = item.get("url")
                if not isinstance(url, str) or not url.startswith(("https://", "http://")):
                    continue
                returned.append({
                    "kind": "video",
                    "id": f"VID{index}",
                    "title": str(item.get("title") or "Retrieved video")[:250],
                    "url": url,
                    "content": str(item.get("description") or "")[:900],
                    "platform": str(item.get("platform") or ""),
                    "thumbnail_url": str(item.get("thumbnail_url") or ""),
                    "source": str(item.get("source") or ""),
                })
            return returned

        if kind == "read_webpage":
            urls = action.get("urls", [])
            if isinstance(urls, str):
                urls = [urls]
            if not isinstance(urls, list) or not urls:
                raise ValueError("read_webpage requires one or more URLs.")
            for url in urls[:4]:
                if not isinstance(url, str) or not url.startswith(("https://", "http://")):
                    continue
                page = self.call({"action": "read_webpage", "url": url})
                returned.append({
                    "kind": "web",
                    "id": "PAGE" + str(len(returned) + 1),
                    "title": str(page.get("title") or "Retrieved webpage")[:250],
                    "url": str(page.get("url") or url),
                    "content": str(page.get("content") or "")[:5000],
                })
            return returned

        raise ValueError(f"Unsupported neural-network retrieval action: {kind}")


class CELMChat:
    def __init__(self):
        torch.set_num_threads(2)
        tokenizer_path = Path(required("CELM_TOKENIZER"))
        checkpoint_path = Path(required("CELM_CHECKPOINT"))
        if not tokenizer_path.is_file():
            raise RuntimeError(f"Tokenizer artifact not found: {tokenizer_path}")
        if not checkpoint_path.is_file():
            raise RuntimeError(f"Neural-network checkpoint not found: {checkpoint_path}")

        tokenizer_bytes = tokenizer_path.read_bytes()
        actual_tokenizer_sha256 = hashlib.sha256(tokenizer_bytes).hexdigest()
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]

        # Fail closed: token IDs are meaningful only with the exact tokenizer
        # vocabulary and special-token mapping used when the model was trained.
        tokenizer_version = config.get("tokenizer_version")
        if tokenizer_version != EXPECTED_TOKENIZER_VERSION:
            raise RuntimeError(
                f"Checkpoint expects tokenizer {tokenizer_version!r}; "
                f"this inference runner requires {EXPECTED_TOKENIZER_VERSION!r}."
            )
        expected_tokenizer_sha256 = config.get("tokenizer_sha256")
        if not expected_tokenizer_sha256 or actual_tokenizer_sha256 != expected_tokenizer_sha256:
            raise RuntimeError("Checkpoint tokenizer SHA-256 does not match the supplied tokenizer artifact.")
        if actual_tokenizer_sha256 != EXPECTED_TOKENIZER_SHA256:
            raise RuntimeError("Supplied tokenizer artifact is not the approved CELM tokenizer release.")
        actual_vocab_size = self.tokenizer.get_vocab_size()
        if int(config["vocab_size"]) != actual_vocab_size:
            raise RuntimeError(
                f"Checkpoint vocabulary {config['vocab_size']} != tokenizer vocabulary {actual_vocab_size}."
            )
        actual_pad_id = self.tokenizer.token_to_id("<|pad|>")
        actual_eos_id = self.tokenizer.token_to_id("<|eos|>")
        if actual_pad_id is None or actual_eos_id is None:
            raise RuntimeError("Tokenizer is missing <|pad|> or <|eos|>.")
        if int(config["pad_token_id"]) != actual_pad_id:
            raise RuntimeError("Checkpoint PAD token ID does not match the tokenizer.")
        if int(config["eos_token_id"]) != actual_eos_id:
            raise RuntimeError("Checkpoint EOS token ID does not match the tokenizer.")

        self.model = CELMTinyGPT(
            vocab_size=actual_vocab_size,
            seq_len=int(config["sequence_length"]),
            pad_id=actual_pad_id,
            width=int(config["width"]),
            layers=int(config["layers"]),
            heads=int(config["heads"]),
        )
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.model.eval()
        self.eos_id = actual_eos_id
        self.max_context = int(config["sequence_length"])

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 110) -> str:
        ids = self.tokenizer.encode(prompt).ids
        if not ids:
            raise RuntimeError("Prompt produced no tokens.")
        if len(ids) > self.max_context:
            raise RuntimeError(
                f"Prompt has {len(ids)} tokens but CELM context is {self.max_context}; "
                "refusing to silently discard controller instructions."
            )
        prefix = ids
        output = list(prefix)
        for _ in range(max_new_tokens):
            x = torch.tensor([output[-self.max_context:]], dtype=torch.long)
            logits = self.model(x)[0, -1]
            next_id = int(torch.argmax(logits).item())
            if next_id == self.eos_id:
                break
            output.append(next_id)
        return self.tokenizer.decode(output[len(prefix):]).strip()

    def decide_queries(self, question: str, evidence: list[dict[str, Any]]) -> str:
        compact = [
            " ".join(str(part) for part in (
                item.get("kind", ""), item.get("id", ""), item.get("title", ""),
                item.get("url", ""), item.get("content", "")[:180]
            ) if part)
            for item in evidence[-3:]
        ]
        evidence_text = " || ".join(compact) if compact else "none"
        prompt = build_query_prompt(question, evidence_text)
        return self.generate(prompt, max_new_tokens=64).strip()

    def generate_answer(self, question: str, evidence: list[dict[str, Any]]) -> str:
        evidence_text = "\n".join(
            f"[{item.get('id','')}] {item.get('title','')} {item.get('url','')} {item.get('content','')[:900]}"
            for item in evidence[-6:]
        ) or "No external evidence was retrieved."
        prompt = build_answer_prompt(question, evidence_text)
        return self.generate(prompt, max_new_tokens=120).strip()

    @staticmethod
    def parse_queries(raw: str) -> list[dict[str, str]]:
        """Parse the same textual action targets used by the fine-tuning script."""
        text = raw.strip()
        if not text:
            raise ValueError("Query-generation target was empty.")
        if text.upper() == "NONE":
            return []
        prefixes = {
            "INTERNAL:": "search_internal",
            "WEB:": "search_web",
            "IMAGE:": "search_images",
            "VIDEO:": "search_videos",
            "READ:": "read_webpage",
        }
        items: list[dict[str, str]] = []
        for line in text.splitlines():
            line = line.strip().lstrip("-* ").strip()
            if not line:
                continue
            matched = next((p for p in prefixes if line.upper().startswith(p)), None)
            if matched is None:
                raise ValueError(
                    "Query target lines must start with INTERNAL:, WEB:, IMAGE:, VIDEO:, READ:, or NONE."
                )
            value = line.split(":", 1)[1].strip()
            if len(value) < 2:
                raise ValueError(f"{matched} requires a non-empty query or URL.")
            items.append({"action": prefixes[matched], "query": value})
        if not items:
            raise ValueError("Query target did not contain an executable action.")
        return items[:3]


def answer(question: str, max_actions: int = 6) -> dict:
    question = question.strip()
    if not question:
        raise ValueError("Question is required.")
    if not 1 <= max_actions <= 10:
        raise ValueError("max_actions must be between 1 and 10.")

    model = CELMChat()
    retrieval = RetrievalClient()
    evidence: list[dict[str, Any]] = []
    action_log: list[dict[str, Any]] = []

    for turn in range(max_actions):
        try:
            generated = model.decide_queries(question, evidence)
            queries = model.parse_queries(generated)
        except Exception as exc:
            return {
                "answer": "CELM could not produce a valid query-generation target.",
                "status": "query_generation_invalid",
                "controller_error": str(exc),
                "actions_completed": action_log,
                "citations": [],
            }

        if not queries:
            answer_text = model.generate_answer(question, evidence)
            if not answer_text:
                return {"answer": "CELM generated an empty answer.", "status": "empty_answer",
                        "actions_completed": action_log, "citations": []}
            citations = [{
                "type": "internal" if item["kind"] == "internal" else "web",
                "id": item["id"], "title": item["title"],
                **({"url": item["url"]} if item.get("url") else {}),
            } for item in evidence if item.get("kind") in ("internal", "web", "web_search_result")]
            return {
                "answer": answer_text,
                "status": "neural_network_generated_answer",
                "actions_completed": action_log,
                "citations": citations,
                "warning": "Experimental fine-tuned checkpoint; verify generated claims against cited evidence.",
            }

        for query_action in queries:
            action_log.append({"turn": turn + 1, "neural_network_query_target": query_action})
            try:
                execution_action = {
                    "action": query_action["action"],
                    "query": query_action["query"],
                    "queries": [query_action["query"]],
                }
                if query_action["action"] == "read_webpage":
                    execution_action["urls"] = [query_action["query"]]
                new_items = retrieval.execute(execution_action)
            except Exception as exc:
                action_log[-1]["execution_error"] = str(exc)
                continue
            existing = {(item["kind"], item.get("id"), item.get("url")) for item in evidence}
            for item in new_items:
                key = (item["kind"], item.get("id"), item.get("url"))
                if key not in existing:
                    item["id"] = "E" + str(len(evidence) + 1)
                    evidence.append(item)
                    existing.add(key)
            action_log[-1]["results_returned"] = len(new_items)

    return {
        "answer": "CELM's neural network used its research-action limit without issuing a final answer. More evidence or another research cycle is required.",
        "status": "neural_network_research_limit_reached",
        "actions_completed": action_log,
        "evidence_returned": len(evidence),
        "citations": [],
        "warning": "The executor did not make a sufficiency decision. Increase the action limit or improve the controller model after evaluation.",
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Ask CELM using neural-network-directed research.")
    parser.add_argument("question")
    parser.add_argument("--max-actions", type=int, default=6)
    args = parser.parse_args()
    print(json.dumps(answer(args.question, args.max_actions), ensure_ascii=False, indent=2))
