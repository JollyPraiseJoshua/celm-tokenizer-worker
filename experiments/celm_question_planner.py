#!/usr/bin/env python3
"""CELM question understanding and information planning baseline.

This is a transparent, deterministic first milestone. It produces an inspectable
plan for downstream retrieval and sufficiency assessment; it is not a trained
language-understanding model and must not be presented as one.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CURRENT_CUES = {
    "latest", "current", "currently", "today", "yesterday", "this week",
    "this month", "2026", "2025", "recent", "newest", "now", "price",
    "exchange rate", "weather", "president", "election", "news", "opening hours",
}
FOLLOW_UP_CUES = {
    "it", "that", "those", "these", "they", "them", "there", "why", "how",
    "what about", "and then", "continue", "explain more", "tell me more",
}
STOPWORDS = set("""
a an the and or but if then else when while where what which who whom whose why how
is are was were be been being do does did have has had can could should would will
shall may might must to of in on at by for from with about into over under between
this that these those it its as than so very also not no yes you your we they them
he she his her i me my our their there here all any each both some such same
""".split())

def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())

def _has_any(text: str, phrases: set[str]) -> bool:
    padded = f" {(text or '').lower()} "
    return any(f" {p} " in padded for p in phrases)

def detect_intent(text: str) -> str:
    t = (text or "").lower().strip()
    if re.search(r"\b(write|draft|compose|rewrite|summari[sz]e|translate)\b", t):
        return "writing"
    if re.search(r"\b(compare|difference between|differentiate|versus|\bvs\b)\b", t):
        return "comparison"
    if re.search(r"\b(calculate|solve|compute|how much is|what is .+ percent of)\b", t):
        return "calculation_or_problem_solving"
    if re.search(r"\b(how do i|how can|steps to|guide me|instructions|plan for)\b", t):
        return "practical_guidance"
    if re.search(r"\b(why|how does|how do|how is|what causes|explain)\b", t):
        return "explanation"
    if re.search(r"\b(what is|who is|when did|where is|define|meaning of)\b", t):
        return "factual_question"
    if re.search(r"\b(should i|recommend|which .* better|best way)\b", t):
        return "recommendation"
    return "general_question"

def extract_subject(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s'-]", " ", (text or "").lower())
    tokens = [w for w in re.findall(r"[a-z0-9]+", cleaned)
              if len(w) > 2 and w not in STOPWORDS]
    # Preserve the user's actual terms. This is a search hint, not a semantic label.
    return " ".join(tokens[:12]) or "unspecified"

def information_requirements(text: str, intent: str) -> list[str]:
    t = (text or "").lower()
    requirements: list[str] = []
    def add(*items: str) -> None:
        for item in items:
            if item not in requirements:
                requirements.append(item)

    if intent == "comparison" or re.search(r"\b(compare|difference|versus|\bvs\b)\b", t):
        add("key characteristics of each item", "shared comparison criteria",
            "important similarities and differences")
    if intent == "explanation" or re.search(r"\b(why|cause|causes|how does|explain)\b", t):
        add("relevant concepts and definitions", "causes or mechanisms",
            "how the mechanisms lead to the observed result")
    if re.search(r"\b(effect|impact|consequence|result)\w*\b", t):
        add("effects and consequences", "conditions that influence those effects")
    if re.search(r"\b(prevent|reduce|improve|solve|fix|overcome)\w*\b", t):
        add("available methods or solutions", "how the methods work",
            "limitations, risks or practical constraints")
    if re.search(r"\b(cost|cheap|afford|budget|price|money|spend|expensive)\w*\b", t):
        add("costs and resource requirements", "lower-cost alternatives")
    if intent == "practical_guidance":
        add("prerequisites and resources", "ordered practical steps",
            "risks and common mistakes", "how to assess whether the approach worked")
    if intent == "calculation_or_problem_solving":
        add("relevant facts, values and assumptions", "method or governing rule",
            "worked solution and result")
    if intent == "writing":
        add("purpose and audience", "required content and structure")
    if intent == "recommendation":
        add("decision criteria", "available options and trade-offs",
            "recommendation with reasons and caveats")
    if not requirements:
        add("direct answer to the question", "supporting facts or explanation")
    if re.search(r"\b(example|for example|illustrate)\b", t):
        add("a relevant illustrative example")
    return requirements

def make_plan(question: str, conversation_context: str | None = None) -> dict[str, Any]:
    question = (question or "").strip()
    if not question:
        raise ValueError("Question must not be empty.")
    intent = detect_intent(question)
    current = _has_any(question, CURRENT_CUES)
    words = _words(question)
    context_used = bool(conversation_context and _has_any(question, FOLLOW_UP_CUES))
    # Short referential follow-ups need previous context; do not invent a subject.
    needs_context = len(words) <= 7 and any(w in FOLLOW_UP_CUES for w in words)
    subject_source = f"{conversation_context or ''} {question}" if context_used else question
    subject = extract_subject(subject_source)
    return {
        "schema_version": "1.0",
        "engine": "CELM question understanding and information planning baseline",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "intent": intent,
        "subject": subject,
        "subject_is_search_hint_not_verified_semantics": True,
        "response_style": {
            "writing": "requested_writing_format",
            "comparison": "conversational_comparison_with_reasons",
            "calculation_or_problem_solving": "step_by_step_explanation",
            "practical_guidance": "conversational_practical_steps",
            "explanation": "conversational_explanation_with_examples_when_useful",
            "factual_question": "direct_conversational_answer_with_context",
            "recommendation": "reasoned_recommendation_with_tradeoffs",
            "general_question": "conversational_answer",
        }[intent],
        "information_needed": information_requirements(question, intent),
        "requires_current_information": current,
        "conversation_context_used": context_used,
        "needs_clarification_or_context": needs_context,
        "planning_confidence": "heuristic",
        "limitations": [
            "This baseline uses transparent linguistic rules, not a trained semantic model.",
            "The subject field is a lexical search hint and may need correction by later semantic understanding.",
            "The plan describes likely information needs; it does not prove the corpus contains that information.",
            "Knowledge sufficiency must be assessed after retrieval, requirement by requirement.",
        ],
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", help="Question or user request")
    parser.add_argument("--context", default="", help="Optional previous conversation context")
    parser.add_argument("--input-file", default="", help="JSON file containing question and optional context")
    parser.add_argument("--output", default="", help="Optional output JSON path")
    args = parser.parse_args()
    if args.input_file:
        payload = json.loads(Path(args.input_file).read_text(encoding="utf-8"))
        question = payload.get("question", "")
        context = payload.get("conversation_context", args.context)
    else:
        question, context = args.question or "", args.context
    result = make_plan(question, context or None)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"CELM PLANNING FAILED: {exc}", file=sys.stderr)
        raise
