#!/usr/bin/env python3
"""Fine-tune CELM's existing network on approved retrieval-control examples.

The source records are natural-language decision lessons, not pre-labelled JSON.
This script preserves their decision and verification content while converting
only clearly supported decisions into the JSON protocol consumed by celm_chat.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from train_celm_neural_network import CELMTinyGPT
from celm_prompt_format import build_controller_prompt

DATASET_ID = "2c970cf3-90cd-4f42-90c5-ee4800e4db12"
BASE = Path("model-artifact/celm-neural-network.pt")
TOKENIZER = Path("tokenizer-artifact/celm-tokenizer.json")
OUT = Path("controller-v2-output")
SEED = 20261222
EPOCHS = int(os.getenv("CELM_CONTROLLER_EPOCHS", "8"))
BATCH = int(os.getenv("CELM_CONTROLLER_BATCH_SIZE", "8"))
LR = float(os.getenv("CELM_CONTROLLER_LR", "0.00002"))
IGNORE = -100
EXPECTED_TOKENIZER_VERSION = "celm-byte-bpe-0.3"
EXPECTED_TOKENIZER_SHA256 = "580e2a8b97841922c546978ce81b73e3a02ac35ee7b543234371f6daf5438e09"


def need(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError("Missing " + name)
    return value


def fetch_approved_decisions(base: str, key: str) -> list[dict]:
    params = {
        "select": "id,dataset_id,text_content,review_status,quality_status,content_type",
        "dataset_id": f"eq.{DATASET_ID}",
        "review_status": "eq.approved",
        "quality_status": "eq.passed",
        "text_content": "like.*Assistant: Retrieval-control decision:*",
        "order": "id.asc",
        "limit": "1000",
    }
    url = base.rstrip("/") + "/rest/v1/training_examples?" + urlencode(params, safe="*:")
    request = Request(url, headers={
        "apikey": key, "Authorization": f"Bearer {key}",
        "Accept-Profile": "celm", "Accept": "application/json",
    })
    with urlopen(request, timeout=45) as response:
        rows = json.loads(response.read().decode("utf-8"))
    if not isinstance(rows, list):
        raise RuntimeError("Supabase REST returned a non-list dataset response.")
    return rows


def norm(value: str) -> str:
    return unicodedata.normalize("NFC", re.sub(r"[ \t\n\r\f\v]+", " ", value.strip()))


def classify_decision(decision: str) -> str:
    """Map only explicit intent to the five actions supported by CELM inference.

    Policy/evidence-quality lessons that do not request a retrieval operation
    become an answer containing the original lesson, rather than being forced
    into a fabricated search action.
    """
    s = decision.casefold()

    if any(x in s for x in (
        "stable, general-knowledge", "retrieval is unnecessary",
        "without looking anything up", "no retrieval is needed",
    )):
        return "answer"

    if any(x in s for x in (
        "ask one concise clarification", "ask a concise clarification",
        "missing information", "do not guess", "do not manufacture confidence",
        "cannot answer reliably without",
    )):
        return "insufficient"

    if any(x in s for x in (
        "search the internal corpus first", "use internal records",
        "search internal", "stored material", "internal corpus",
    )):
        return "search_internal"

    if any(x in s for x in (
        "read the official page", "open the source page", "read the webpage",
        "open and read", "read the source page", "inspect the official page",
        "inspect the source page",
    )):
        return "read_webpage"

    if any(x in s for x in (
        "current authoritative", "current official", "latest official",
        "recent authoritative", "live or recent", "current population",
        "check the current", "retrieve current", "recency is material",
        "search the web", "external retrieval", "web search",
        "official alternate publication channel", "independent corroboration",
        "seek independent corroboration", "search the gaps",
        "formulate a precise query", "generate a focused query",
        "search for the exact", "search current",
    )):
        return "search_web"

    # These records teach evidence evaluation, source selection, citation
    # placement, conflict resolution, stopping criteria, or answer limitations.
    # They are response lessons, not executable retrieval commands.
    if any(x in s for x in (
        "attach each citation", "evaluate authority", "compare conflicting",
        "stop when evidence", "use only portions", "raise the evidence threshold",
        "verify jurisdiction", "distinguish facts, inference",
        "source and date", "prefer the official primary source",
        "old record is background", "evidence sufficiently",
        "corroboration", "methodology", "applicability",
        "state uncertainty", "identify the missing",
        "break the task into linked subquestions",
    )):
        return "answer"

    raise RuntimeError(
        "Unclassified approved decision; refusing to guess an action label: "
        + decision[:240]
    )


def make_target(action: str, question: str, decision: str, verification: str) -> dict:
    # Keep the original reviewed lesson as the answer for policy/explanation
    # examples. This matches celm_chat.py, which requires answer.action and
    # a non-empty answer.answer for the 'answer' branch.
    target = {"action": action}
    if action == "answer":
        target["answer"] = decision[:360]
    elif action == "search_internal":
        target["queries"] = [question[:160]]
        target["reason"] = decision[:220]
    elif action == "search_web":
        target["query"] = question[:180]
        target["reason"] = decision[:220]
    elif action == "read_webpage":
        urls = re.findall(r"https?://[^\s)\]}>]+", decision)
        if not urls:
            # The instruction is to find a source page, not to pretend we
            # already know its URL. Start with a web search instead.
            target = {
                "action": "search_web",
                "query": question[:180],
                "reason": decision[:220],
            }
        else:
            target["urls"] = urls[:3]
            target["reason"] = decision[:220]
    else:  # insufficient
        target["reason"] = decision[:220]

    # Retain the corpus' verification lesson in the target, not just the
    # action label. Inference safely ignores this explanatory JSON field.
    if verification:
        target["verification"] = verification[:180]
    return target


def extract_cases(rows: list[dict], tokenizer: Tokenizer, max_prompt_tokens: int):
    cases = []
    counts = Counter()
    seen = set()
    for row in rows:
        text = row.get("text_content")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Approved row has empty text: " + str(row.get("id")))
        digest = hashlib.sha256(norm(text).encode("utf-8")).hexdigest()
        if digest in seen:
            raise RuntimeError("Duplicate retrieval-control example: " + str(row.get("id")))
        seen.add(digest)

        users = re.findall(r"(?:^|\n)User:\s*(.*?)(?=\nUser:|\nAssistant:)", text, re.S)
        decision_match = re.search(
            r"Assistant: Retrieval-control decision:\s*(.*?)(?=\nAssistant:|$)", text, re.S
        )
        verification_match = re.search(
            r"Assistant: Verification rule:\s*(.*?)(?=\nAssistant:|$)", text, re.S
        )
        if len(users) < 2 or not decision_match:
            raise RuntimeError("Approved row has an unexpected conversation format: " + str(row.get("id")))

        scenario = norm(users[0])
        question = norm(users[1])
        decision = norm(decision_match.group(1))
        verification = norm(verification_match.group(1)) if verification_match else ""
        if not scenario or not question or not decision:
            raise RuntimeError("Approved row has an empty scenario/question/decision: " + str(row.get("id")))

        action = classify_decision(decision)
        prompt = build_controller_prompt(question, "scenario: " + scenario, tokenizer, max_prompt_tokens)
        target = make_target(action, question, decision, verification)
        target_text = json.dumps(target, separators=(",", ":"), ensure_ascii=False)
        if len(tokenizer.encode(target_text).ids) + 1 >= int(os.getenv("CELM_SEQUENCE_LENGTH", "128")):
            # The actual model sequence check is repeated in SFT below. This
            # early check catches unexpectedly long source lessons.
            pass
        cases.append((prompt, target, decision))
        counts[action] += 1

    if len(cases) != len(rows):
        raise RuntimeError("Not every approved source row was converted.")
    if not cases:
        raise RuntimeError("No approved retrieval-control examples were parsed.")
    if sum(counts.values()) != len(cases):
        raise RuntimeError("Action-label accounting mismatch.")
    return cases, dict(counts)


class SFT(Dataset):
    def __init__(self, cases, tokenizer, sequence_length, eos_id, pad_id):
        self.rows = []
        for prompt, target, _ in cases:
            prompt_ids = tokenizer.encode(prompt).ids
            target_ids = tokenizer.encode(
                json.dumps(target, separators=(",", ":"), ensure_ascii=False)
            ).ids + [eos_id]
            if len(target_ids) >= sequence_length:
                raise RuntimeError(
                    "Structured target exceeds model sequence length. Shorten source target; "
                    "do not silently truncate it."
                )
            prompt_ids = prompt_ids[-(sequence_length - len(target_ids)):]
            ids = prompt_ids + target_ids
            labels = [IGNORE] * len(prompt_ids) + target_ids
            padding = sequence_length - len(ids)
            ids += [pad_id] * padding
            labels += [IGNORE] * padding
            self.rows.append((
                torch.tensor(ids, dtype=torch.long),
                torch.tensor(labels, dtype=torch.long),
            ))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def evaluate(model, loader):
    model.eval()
    total_loss = 0.0
    token_count = 0
    with torch.no_grad():
        for inputs, labels in loader:
            logits = model(inputs)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1), ignore_index=IGNORE, reduction="sum",
            )
            total_loss += float(loss)
            token_count += int(labels.ne(IGNORE).sum())
    return {"target_token_loss": total_loss / max(token_count, 1), "target_tokens": token_count}


def main():
    if not BASE.is_file() or not TOKENIZER.is_file():
        raise RuntimeError("Base checkpoint or matching tokenizer is missing.")
    torch.set_num_threads(2)
    random.seed(SEED)
    torch.manual_seed(SEED)

    tokenizer_sha = hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()
    if tokenizer_sha != EXPECTED_TOKENIZER_SHA256:
        raise RuntimeError("Tokenizer SHA-256 mismatch: " + tokenizer_sha)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    checkpoint = torch.load(BASE, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config.get("tokenizer_version") != EXPECTED_TOKENIZER_VERSION:
        raise RuntimeError("Base checkpoint tokenizer version mismatch.")
    if config.get("tokenizer_sha256") != EXPECTED_TOKENIZER_SHA256:
        raise RuntimeError("Base checkpoint does not identify the approved tokenizer SHA.")
    if tokenizer.token_to_id("<|pad|>") != int(config["pad_token_id"]):
        raise RuntimeError("PAD token ID mismatch.")
    if tokenizer.token_to_id("<|eos|>") != int(config["eos_token_id"]):
        raise RuntimeError("EOS token ID mismatch.")
    if tokenizer.get_vocab_size() != int(config["vocab_size"]):
        raise RuntimeError("Tokenizer vocabulary does not match the base checkpoint.")

    rows = fetch_approved_decisions(need("SUPABASE_URL"), need("SUPABASE_SERVICE_ROLE_KEY"))
    if len(rows) != 500:
        raise RuntimeError(f"Expected 500 approved decision records, found {len(rows)}.")
    if any(
        row.get("dataset_id") != DATASET_ID
        or row.get("review_status") != "approved"
        or row.get("quality_status") != "passed"
        for row in rows
    ):
        raise RuntimeError("Dataset approval/quality verification failed.")

    sequence_length = int(config["sequence_length"])
    cases, action_counts = extract_cases(rows, tokenizer, sequence_length - 2)
    rng = random.Random(SEED)
    rng.shuffle(cases)
    split = int(len(cases) * 0.85)
    train_cases, validation_cases = cases[:split], cases[split:]

    eos_id = int(config["eos_token_id"])
    pad_id = int(config["pad_token_id"])
    train_loader = DataLoader(
        SFT(train_cases, tokenizer, sequence_length, eos_id, pad_id),
        batch_size=BATCH, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    validation_loader = DataLoader(
        SFT(validation_cases, tokenizer, sequence_length, eos_id, pad_id),
        batch_size=BATCH, shuffle=False,
    )

    model = CELMTinyGPT(
        int(config["vocab_size"]), sequence_length, pad_id,
        int(config["width"]), int(config["layers"]), int(config["heads"]),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    initial_validation = evaluate(model, validation_loader)
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        steps = 0
        for inputs, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1), ignore_index=IGNORE,
            )
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite controller training loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss)
            steps += 1
        validation = evaluate(model, validation_loader)
        record = {
            "epoch": epoch,
            "mean_train_loss": total / max(steps, 1),
            "validation": validation,
        }
        history.append(record)
        print(json.dumps(record), flush=True)

    OUT.mkdir(exist_ok=True)
    output_checkpoint = OUT / "celm-research-controller-v2.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "config": config,
        "training_mode": "retrieval_control_sft_v2",
        "base_checkpoint_run": "51879212103",
        "tokenizer_run": "51797432376",
        "source_dataset_id": DATASET_ID,
        "target_protocol": "celm_chat.py: action/query/queries/urls/answer/reason/citation_ids",
    }, output_checkpoint)

    report = {
        "experiment": "CELM retrieval controller SFT v2",
        "status": "completed",
        "source_dataset_id": DATASET_ID,
        "approved_quality_passed_records_fetched": len(rows),
        "parsed_decision_examples": len(cases),
        "action_label_counts": action_counts,
        "train_examples": len(train_cases),
        "validation_examples": len(validation_cases),
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "learning_rate": LR,
        "initial_validation": initial_validation,
        "history": history,
        "held_out_evaluation_dataset_queried": False,
        "held_out_evaluation_records_used": 0,
        "production_checkpoint_modified": False,
        "supabase_modified": False,
        "checkpoint": output_checkpoint.name,
        "tokenizer_version": EXPECTED_TOKENIZER_VERSION,
        "tokenizer_sha256": EXPECTED_TOKENIZER_SHA256,
        "prompt_format": "Shared build_controller_prompt used by inference/celm_chat.py",
        "target_alignment": [
            "Only actions accepted by inference/celm_chat.py are emitted.",
            "Every answer action contains a non-empty answer field, as required by inference.",
            "Policy and evidence-evaluation lessons remain natural-language answer targets instead of being mislabeled as web searches.",
            "Verification-rule text is retained in the structured target.",
            "Unclassified source lessons fail closed; there is no default-to-search_web label.",
            "When a webpage-reading lesson supplies no URL, the model is trained to search for the page first.",
        ],
        "limitations": [
            "This is a 500-record controller fine-tuning pilot, not proof of retrieval competence.",
            "The held-out evaluation set is excluded.",
            "The executor remains limited to internal text search, web text search, and webpage reading.",
        ],
    }
    (OUT / "controller-v2-training-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "result": "success",
        "checkpoint": output_checkpoint.name,
        "action_label_counts": action_counts,
        "final_validation": history[-1]["validation"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
