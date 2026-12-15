#!/usr/bin/env python3
"""CELM inference pipeline with evidence-gated internal and web retrieval.

Required environment:
  CELM_CHECKPOINT=path/to/celm-neural-network.pt
  CELM_TOKENIZER=path/to/celm-tokenizer.json
  CELM_RETRIEVAL_URL=https://<project>.supabase.co/functions/v1/celm-retrieval
  SUPABASE_ANON_KEY=<publishable-or-legacy-anon-key>
  CELM_USER_ACCESS_TOKEN=<signed-in user's access token>
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import torch
from tokenizers import Tokenizer

from train_celm_neural_network import CELMTinyGPT


def required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value


class RetrievalClient:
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

    def gather(self, question: str) -> dict:
        internal = self.call({"action": "search_internal", "query": question})
        internal_results = internal.get("results") or []
        best = max((float(x.get("relevance", 0)) for x in internal_results), default=0.0)
        # This is a conservative lexical sufficiency heuristic, not a semantic verifier.
        sufficient = len(internal_results) >= 2 and best >= 0.5
        evidence = []
        citations = []
        for item in internal_results[:5]:
            content = str(item.get("content") or "").strip()
            if content:
                evidence.append(content[:1400])
                citations.append({
                    "type": "internal",
                    "id": item.get("id"),
                    "title": item.get("title") or "CELM training corpus",
                })

        web_diagnostics = None
        if not sufficient:
            web = self.call({"action": "search_web", "query": question})
            web_diagnostics = web.get("diagnostics")
            for item in (web.get("results") or [])[:4]:
                url = item.get("url") or item.get("link") or item.get("source_url")
                if isinstance(url, dict):
                    url = url.get("uri")
                if not isinstance(url, str) or not url.startswith(("https://", "http://")):
                    continue
                page = self.call({"action": "read_webpage", "url": url})
                page_text = str(page.get("content") or "").strip()
                if page_text:
                    evidence.append(page_text[:3500])
                    citations.append({
                        "type": "web",
                        "title": page.get("title") or item.get("title") or "Web source",
                        "url": page.get("url") or url,
                    })

        return {
            "internal_result_count": len(internal_results),
            "internal_best_lexical_relevance": best,
            "internal_sufficiency_heuristic": sufficient,
            "web_search_used": not sufficient,
            "web_diagnostics": web_diagnostics,
            "evidence": evidence[:8],
            "citations": citations[:8],
            "evidence_available": bool(evidence),
        }


class CELMChat:
    def __init__(self):
        torch.set_num_threads(2)
        self.tokenizer = Tokenizer.from_file(required("CELM_TOKENIZER"))
        checkpoint = torch.load(required("CELM_CHECKPOINT"), map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        if config.get("tokenizer_version") != "celm-byte-bpe-0.2":
            raise RuntimeError("Checkpoint/tokenizer version mismatch.")
        self.model = CELMTinyGPT(
            vocab_size=int(config["vocab_size"]),
            seq_len=int(config["sequence_length"]),
            pad_id=int(config["pad_token_id"]),
            width=int(config["width"]),
            layers=int(config["layers"]),
            heads=int(config["heads"]),
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.pad_id = int(config["pad_token_id"])
        self.eos_id = int(config["eos_token_id"])
        self.max_context = int(config["sequence_length"])

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 120) -> str:
        ids = self.tokenizer.encode(prompt).ids
        if not ids:
            raise RuntimeError("Prompt produced no tokens.")
        output = list(ids[-self.max_context:])
        for _ in range(max_new_tokens):
            context = output[-self.max_context:]
            x = torch.tensor([context], dtype=torch.long)
            logits = self.model(x)[0, -1]
            # Greedy decoding is deterministic and avoids unsupported claims of sampling quality.
            next_id = int(torch.argmax(logits).item())
            if next_id == self.eos_id:
                break
            output.append(next_id)
        continuation = output[len(ids[-self.max_context:]):]
        return self.tokenizer.decode(continuation).strip()


def answer(question: str, max_new_tokens: int = 120) -> dict:
    question = question.strip()
    if not question:
        raise ValueError("Question is required.")
    retrieval = RetrievalClient().gather(question)
    if not retrieval["evidence_available"]:
        return {
            "answer": "I could not retrieve enough evidence to answer this question reliably.",
            "status": "insufficient_evidence",
            "retrieval": {k: v for k, v in retrieval.items() if k != "evidence"},
            "citations": [],
        }

    evidence_text = "\n\n".join(retrieval["evidence"])
    prompt = (
        "Question: " + question + "\n"
        "Evidence: " + evidence_text + "\n"
        "Answer the question using the evidence. If the evidence does not support a claim, "
        "say what is unknown. Do not invent facts. Give a clear, direct answer.\n"
        "Answer:"
    )
    model = CELMChat()
    generated = model.generate(prompt, max_new_tokens=max_new_tokens)
    return {
        "answer": generated or "The model did not generate a usable answer.",
        "status": "generated_with_retrieved_evidence" if generated else "generation_empty",
        "retrieval": {k: v for k, v in retrieval.items() if k != "evidence"},
        "citations": retrieval["citations"],
        "warning": "CELM is an early experimental model; generated answers require evaluation and may be inaccurate.",
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Ask CELM with evidence-gated retrieval.")
    parser.add_argument("question")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    args = parser.parse_args()
    print(json.dumps(answer(args.question, args.max_new_tokens), ensure_ascii=False, indent=2))
