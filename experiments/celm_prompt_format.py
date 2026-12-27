"""Shared CELM prompt formats used identically by training and inference."""
from __future__ import annotations

def _compact(value: str, limit: int) -> str:
    return " ".join(str(value).split())[:limit]

def build_answer_prompt(question: str, evidence: str = "") -> str:
    return "CELM|Q:" + _compact(question, 220) + "|E:" + _compact(evidence, 420) + "|A:"

def build_query_prompt(question: str, evidence: str = "") -> str:
    return "CELM|Q:" + _compact(question, 220) + "|E:" + _compact(evidence, 420) + "|QUERIES:"

def build_bounded_prompt(kind: str, question: str, evidence: str, tokenizer, max_tokens: int) -> str:
    """Keep the shared training prefix/target markers while fitting inference context."""
    if kind not in ("answer", "query"):
        raise ValueError("kind must be 'answer' or 'query'")
    q = _compact(question, 220)
    e = _compact(evidence, 420)
    suffix = "|A:" if kind == "answer" else "|QUERIES:"
    def make() -> str:
        return "CELM|Q:" + q + "|E:" + e + suffix
    # Preserve the question first; evidence is expendable and trimmed first.
    while len(tokenizer.encode(make()).ids) > max_tokens and e:
        e = e[:max(0, int(len(e) * 0.75))]
    while len(tokenizer.encode(make()).ids) > max_tokens and len(q) > 24:
        q = q[:max(24, int(len(q) * 0.8))]
    if len(tokenizer.encode(make()).ids) > max_tokens:
        raise ValueError(f"CELM {kind} prompt cannot fit {max_tokens}-token context even after safe compaction.")
    return make()

def build_controller_prompt(question: str, evidence: str, tokenizer, max_tokens: int) -> str:
    return build_bounded_prompt("query", question, evidence, tokenizer, max_tokens)
