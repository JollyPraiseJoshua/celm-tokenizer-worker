"""Convert every eligible CELM corpus row into grounded A: and/or QUERIES: tasks."""
from __future__ import annotations
import json
import re
from typing import Any

from celm_prompt_format import build_answer_prompt, build_query_prompt


def _unwrap_json(value: str) -> Any:
    obj: Any = value
    for _ in range(3):
        if not isinstance(obj, str):
            break
        try:
            obj = json.loads(obj)
        except Exception:
            break
    return obj


def _field(text: str, name: str, next_names: tuple[str, ...] = ()) -> str:
    stop = "|".join(re.escape(x) for x in next_names)
    pattern = rf"(?:^|\n){re.escape(name)}:\s*(.*?)(?=\n(?:{stop}):\s*|\Z)" if stop else rf"(?:^|\n){re.escape(name)}:\s*(.*?)(?=\n[A-Z][A-Za-z ]+:\s*|\Z)"
    match = re.search(pattern, text, flags=re.S)
    return " ".join(match.group(1).split()).strip() if match else ""


def _passage_tasks(text: str, tokenizer, seq: int) -> list[dict]:
    """Train plain-text records as next-span generation without inventing a question."""
    ids = tokenizer.encode(text).ids
    if not ids:
        return []
    target_window = max(24, min(seq // 2, seq - 48))
    context_window = max(16, min(seq // 4, 100))
    tasks = []
    cursor = 0
    while cursor < len(ids):
        end = min(len(ids), cursor + target_window)
        context_ids = ids[max(0, cursor - context_window):cursor]
        context = tokenizer.decode(context_ids) if context_ids else "Beginning of the supplied passage."
        target = tokenizer.decode(ids[cursor:end]).strip()
        if target:
            tasks.append({
                "mode": "answer",
                "prompt": build_answer_prompt("Continue the supplied passage.", context),
                "target": target,
            })
        cursor = end
    return tasks


def format_row(row: dict, tokenizer, seq: int) -> tuple[list[dict], str]:
    raw = str(row.get("text_content") or "").strip()
    if not raw:
        return [], "empty_text_content"

    obj = _unwrap_json(raw)
    tasks: list[dict] = []

    # Structured retrieval-control JSON. Some rows are JSON encoded twice.
    if isinstance(obj, dict):
        state = obj.get("state") or {}
        target = obj.get("target") or {}
        category = str(obj.get("category") or "")
        question = str(state.get("question") or "").strip()
        evidence_items = state.get("evidence") or []
        evidence = " ".join(
            str(item.get("content") or "") for item in evidence_items
            if isinstance(item, dict)
        )
        answer = str(target.get("supported_claim") or target.get("answer") or "").strip()
        if category == "answer_from_sufficient_context" and question and answer:
            tasks.append({"mode": "answer", "prompt": build_answer_prompt(question, evidence), "target": answer})
            tasks.append({"mode": "query", "prompt": build_query_prompt(question, evidence), "target": "NONE"})
        payload = target.get("payload") or {}
        action = str(payload.get("action") or target.get("action") or "").lower()
        prefixes = {
            "search_internal": "INTERNAL: ",
            "search_web": "WEB: ",
            "search_images": "IMAGE: ",
            "search_videos": "VIDEO: ",
            "read_webpage": "READ: ",
        }
        prefix = prefixes.get(action)
        value = payload.get("url") if action == "read_webpage" else payload.get("query")
        query = str(value or "").strip()
        if prefix and len(query) >= 2:
            if action == "read_webpage" and not re.match(r"^https?://[^/\s]+", query):
                return tasks, "invalid_read_url" if not tasks else "answer_only_invalid_read_url"
            if question:
                tasks.append({
                    "mode": "query",
                    "prompt": build_query_prompt(question, evidence),
                    "target": prefix + query,
                })
        if tasks:
            return tasks, "structured_json_targets"
        return [], "unrecognized_or_targetless_structured_json"

    # Explicit question/answer records.
    qa = re.search(r"(?:^|\n)Question:\s*(.*?)\nAnswer:\s*(.*)\Z", raw, flags=re.S | re.I)
    if qa:
        question, answer = qa.group(1).strip(), qa.group(2).strip()
        if question and answer:
            return [{"mode": "answer", "prompt": build_answer_prompt(question), "target": answer}], "question_answer"

    # Multi-turn conversational records; each user/assistant pair is its own A: task.
    turns = re.findall(
        r"(?:^|\n)User:\s*(.*?)\nAssistant:\s*(.*?)(?=\nUser:|\Z)",
        raw, flags=re.S | re.I
    )
    if turns:
        for question, answer in turns:
            question, answer = question.strip(), answer.strip()
            if question and answer:
                tasks.append({"mode": "answer", "prompt": build_answer_prompt(question), "target": answer})
        if tasks:
            return tasks, "dialogue_pairs"

    # Natural-language retrieval-control records with explicit labelled fields.
    if raw.startswith("CELM retrieval-control training example"):
        topic = _field(raw, "Topic", ("User scenario", "User request"))
        question = _field(raw, "User request", ("Retrieval decision",))
        sections = []
        for name in (
            "Retrieval decision", "Internal knowledge boundary", "Preferred sources",
            "Query generation", "Evidence evaluation", "Answer rule"
        ):
            value = _field(raw, name, (
                "Retrieval decision", "Internal knowledge boundary", "Preferred sources",
                "Query generation", "Evidence evaluation", "Answer rule"
            ))
            if value:
                sections.append(name + ": " + value)
        if topic and question and sections:
            tasks.append({
                "mode": "answer",
                "prompt": build_answer_prompt(question, "Topic: " + topic),
                "target": " ".join(sections),
            })
            tasks.append({
                "mode": "query",
                "prompt": build_query_prompt(question, "Topic: " + topic),
                "target": "INTERNAL: " + topic + "\nWEB: " + topic,
            })
            return tasks, "retrieval_control_prose"

    # Competence examples that explicitly describe an internal-first/external-if-needed strategy.
    if raw.startswith("Training example:") and "Retrieval strategy:" in raw:
        request_match = re.search(r"A user asks about (.*?)(?:\. Context:|\.)", raw, flags=re.I)
        topic = request_match.group(1).strip() if request_match else ""
        strategy = raw.split("Retrieval strategy:", 1)[1].strip()
        if topic and strategy:
            question = "How should CELM answer a question about " + topic + "?"
            tasks.append({"mode": "answer", "prompt": build_answer_prompt(question), "target": strategy})
            tasks.append({
                "mode": "query",
                "prompt": build_query_prompt(question),
                "target": "INTERNAL: " + topic + "\nWEB: " + topic,
            })
            return tasks, "retrieval_strategy_prose"

    # Other plain-text records (including the 633-record general-learning corpus):
    # use a continuation target. This includes all text in A: format without fabricating
    # a question/answer pair or inventing a retrieval label.
    if not raw.lstrip().startswith("{"):
        tasks = _passage_tasks(raw, tokenizer, seq)
        if tasks:
            return tasks, "plain_text_continuation"

    return [], "unclassified_record"
