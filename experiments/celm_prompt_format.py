"""Shared compact prompt formats for CELM supervised learning and inference."""
from __future__ import annotations

import re


def build_answer_prompt(question: str) -> str:
    return "CELM|Q:" + question.strip() + "|A:"


def split_retrieval_prompt(prompt: str) -> tuple[str, str]:
    """Parse legacy retrieval records using explicit field delimiters."""
    _, q_sep, remainder = prompt.partition("Question:")
    if not q_sep:
        raise ValueError("Retrieval prompt is missing the Question field.")
    question, e_sep, evidence_and_suffix = remainder.partition("Evidence:")
    if not e_sep:
        raise ValueError("Retrieval prompt is missing the Evidence field.")
    evidence = re.sub(r"\s*Choose the next action\.?\s*$", "", evidence_and_suffix, flags=re.IGNORECASE).strip()
    question = question.strip()
    if not question:
        raise ValueError("Retrieval prompt has an empty Question field.")
    if not evidence:
        raise ValueError("Retrieval prompt has an empty Evidence field.")
    return question, evidence


def build_controller_prompt(question: str, evidence: str, tokenizer, max_tokens: int) -> str:
    q = " ".join(question.split())[:220]
    e = " ".join(evidence.split())[:420]
    def make() -> str:
        return "CELM|Q:" + q + "|E:" + e + "|JSON:"
    while len(tokenizer.encode(make()).ids) > max_tokens and len(e) > 8:
        e = e[:max(8, int(len(e) * 0.75))]
    while len(tokenizer.encode(make()).ids) > max_tokens and len(q) > 24:
        q = q[:max(24, int(len(q) * 0.8))]
    if len(tokenizer.encode(make()).ids) > max_tokens:
        raise ValueError("CELM controller prompt cannot fit its context window.")
    return make()
