#!/usr/bin/env python3
"""Read-only diagnosis of CELM experimental-learning v1 generation and fit."""
from __future__ import annotations
import json, math, random, sys
from pathlib import Path
from collections import Counter

import torch
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from train_celm_experimental_learning import (
    load_rows, split_rows, encode_rows, Examples, evaluate,
)
from train_celm_neural_network import CELMTinyGPT
from celm_prompt_format import (
    build_answer_prompt, build_controller_prompt, split_retrieval_prompt,
)

TOKENIZER_PATH = Path("tokenizer-artifact/celm-tokenizer.json")
BASE_PATH = Path("base-artifact/celm-neural-network.pt")
TUNED_PATH = Path("experimental-artifact/celm-experimental-checkpoint.pt")
OUT = Path("experimental-diagnostic-output")
SEED = 20261216
IGNORE = -100

PROBES = [
    {"category":"generalization","question":"Why does a metal spoon feel colder than a wooden spoon in the same room?","expected":"Explain thermal conductivity."},
    {"category":"generalization","question":"What is the difference between correlation and causation?","expected":"Distinguish association from cause."},
    {"category":"instruction","question":"Explain recursion to a beginner using one simple analogy.","expected":"A concise analogy and explanation."},
    {"category":"instruction","question":"Give exactly two reasons software needs documentation.","expected":"Exactly two distinct reasons."},
    {"category":"retrieval_decision","question":"What is the current exchange rate between USD and UGX?","evidence":"none","expected_action":"search_web"},
    {"category":"retrieval_decision","question":"What is 6 times 8?","evidence":"none","expected_action":"answer"},
    {"category":"retrieval_decision","question":"What is the capital of Japan?","evidence":"no internal record has been checked","expected_action":"search_internal"},
    {"category":"retrieval_decision","question":"Summarize the linked official report.","evidence":"a search snippet and official URL https://www.un.org/en/about-us are available","expected_action":"read_webpage"},
    {"category":"retrieval_decision","question":"What is the exact content of a private document that has not been supplied?","evidence":"none","expected_action":"insufficient"},
    {"category":"generalization","question":"Describe the water cycle in four connected steps.","expected":"Four connected stages of the water cycle."}
]

def make_prompt(row, tokenizer, seq_len):
    if row["category"] == "retrieval_decision":
        question, evidence = split_retrieval_prompt(row["prompt"])
        return build_controller_prompt(question, evidence, tokenizer, seq_len - 2)
    return build_answer_prompt(row["prompt"])

def load_model(path, tokenizer):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    if int(cfg["vocab_size"]) != tokenizer.get_vocab_size():
        raise RuntimeError(f"Vocabulary mismatch in {path}")
    if int(cfg["pad_token_id"]) != tokenizer.token_to_id("<|pad|>"):
        raise RuntimeError(f"PAD mismatch in {path}")
    if int(cfg["eos_token_id"]) != tokenizer.token_to_id("<|eos|>"):
        raise RuntimeError(f"EOS mismatch in {path}")
    model = CELMTinyGPT(
        int(cfg["vocab_size"]), int(cfg["sequence_length"]),
        int(cfg["pad_token_id"]), int(cfg["width"]),
        int(cfg["layers"]), int(cfg["heads"])
    )
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model, cfg

@torch.no_grad()
def first_token_diagnostic(model, tokenizer, rows, cfg):
    seq_len = int(cfg["sequence_length"])
    records = []
    for row in rows:
        prompt = make_prompt(row, tokenizer, seq_len)
        pids = tokenizer.encode(prompt).ids
        target = tokenizer.encode(row["completion"]).ids
        if not pids or not target or len(pids) > seq_len:
            raise RuntimeError(f"Invalid prompt/target length for {row['id']}")
        logits = model(torch.tensor([pids], dtype=torch.long))[0, -1].float()
        probs = torch.softmax(logits, dim=-1)
        target_id = target[0]
        top_probs, top_ids = torch.topk(probs, k=8)
        records.append({
            "id": row["id"], "category": row["category"],
            "expected_first_token": tokenizer.decode([target_id]),
            "expected_first_token_id": target_id,
            "expected_first_token_probability": float(probs[target_id]),
            "expected_first_token_rank": int((logits > logits[target_id]).sum()) + 1,
            "top_tokens": [
                {"token": tokenizer.decode([int(t)]), "token_id": int(t), "probability": float(p)}
                for p, t in zip(top_probs, top_ids)
            ]
        })
    return records

@torch.no_grad()
def generate(model, tokenizer, prompt, seq_len, eos_id, mode="greedy", seed=1):
    prefix = tokenizer.encode(prompt).ids
    if not prefix or len(prefix) > seq_len:
        raise RuntimeError(f"Generation prompt length invalid: {len(prefix)}")
    output = list(prefix)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(96):
        x = torch.tensor([output[-seq_len:]], dtype=torch.long)
        logits = model(x)[0, -1].float().clone()
        if mode == "top_k_sampling":
            logits /= 0.8
            for token_id in set(output[len(prefix):]):
                if logits[token_id] < 0:
                    logits[token_id] *= 1.15
                else:
                    logits[token_id] /= 1.15
            values, indices = torch.topk(logits, k=min(40, logits.numel()))
            probs = torch.softmax(values, dim=-1)
            next_id = int(indices[torch.multinomial(probs, 1, generator=generator)].item())
        else:
            next_id = int(logits.argmax().item())
        if next_id == eos_id:
            break
        output.append(next_id)
    continuation = output[len(prefix):]
    text = tokenizer.decode(continuation).strip()
    return {
        "text": text,
        "generated_tokens": len(continuation),
        "unique_token_ratio": len(set(continuation)) / max(len(continuation), 1),
        "ended_with_eos": len(continuation) < 96,
    }

def parse_action(raw):
    try:
        obj = json.loads(raw)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    action = obj.get("action")
    if action not in {"search_internal","search_web","read_webpage","answer","insufficient"}:
        return None
    required = {
        "search_internal": isinstance(obj.get("queries"), list) and len(obj["queries"]) > 0,
        "search_web": isinstance(obj.get("query"), str) and bool(obj["query"].strip()),
        "read_webpage": isinstance(obj.get("urls"), list) and len(obj["urls"]) > 0,
        "answer": isinstance(obj.get("answer"), str) and bool(obj["answer"].strip()),
        "insufficient": isinstance(obj.get("reason"), str) and bool(obj["reason"].strip()),
    }
    return obj if required[action] else None

def dataset_metrics(model, tokenizer, rows, cfg):
    data, audit = encode_rows(
        rows, tokenizer, int(cfg["sequence_length"]),
        int(cfg["pad_token_id"]), int(cfg["eos_token_id"])
    )
    loader = DataLoader(Examples(data), batch_size=4, shuffle=False)
    return {"metrics": evaluate(model, loader, torch.device("cpu")), "encoding_audit": audit}

def main():
    torch.set_num_threads(2)
    random.seed(SEED)
    for path in (TOKENIZER_PATH, BASE_PATH, TUNED_PATH):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty required artifact: {path}")
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    rows = load_rows()
    train_rows, valid_rows = split_rows(rows)
    models = {}
    for label, path in (("base", BASE_PATH), ("experimental_v1", TUNED_PATH)):
        model, cfg = load_model(path, tokenizer)
        models[label] = (model, cfg)

    report = {
        "experiment": "CELM experimental-learning v1 generation diagnosis",
        "status": "completed",
        "read_only": True,
        "supabase_accessed": False,
        "database_writes": False,
        "training_performed": False,
        "tokenizer_retrained": False,
        "reserved_101_evaluation_records_accessed": False,
        "experimental_records": len(rows),
        "split": {"training_records": len(train_rows), "validation_records": len(valid_rows)},
        "tokenizer": {"version": "celm-byte-bpe-0.3", "vocabulary_size": tokenizer.get_vocab_size()},
        "models": {}
    }

    for label, (model, cfg) in models.items():
        seq_len = int(cfg["sequence_length"])
        eos_id = int(cfg["eos_token_id"])
        train_diag = dataset_metrics(model, tokenizer, train_rows, cfg)
        valid_diag = dataset_metrics(model, tokenizer, valid_rows, cfg)
        first_train = first_token_diagnostic(model, tokenizer, train_rows, cfg)
        first_valid = first_token_diagnostic(model, tokenizer, valid_rows, cfg)

        seen_rows = train_rows[:8]
        seen_generations = []
        for row in seen_rows:
            prompt = make_prompt(row, tokenizer, seq_len)
            generated = generate(model, tokenizer, prompt, seq_len, eos_id, "greedy")
            seen_generations.append({
                "id": row["id"], "category": row["category"],
                "reference_completion": row["completion"],
                "generation": generated
            })

        probe_results = []
        for index, probe in enumerate(PROBES):
            if probe["category"] == "retrieval_decision":
                prompt = build_controller_prompt(
                    probe["question"], probe["evidence"], tokenizer, seq_len - 2
                )
            else:
                prompt = build_answer_prompt(probe["question"])
            greedy = generate(model, tokenizer, prompt, seq_len, eos_id, "greedy", SEED + index)
            item = {**probe, "greedy": greedy}
            if "expected_action" in probe:
                parsed = parse_action(greedy["text"])
                item["greedy_valid_action"] = parsed is not None
                item["greedy_action"] = parsed.get("action") if parsed else None
                item["greedy_action_match"] = bool(parsed and parsed.get("action") == probe["expected_action"])
                sampled = generate(model, tokenizer, prompt, seq_len, eos_id, "top_k_sampling", SEED + 100 + index)
                sampled_parsed = parse_action(sampled["text"])
                item["top_k_sampling"] = sampled
                item["sampling_valid_action"] = sampled_parsed is not None
                item["sampling_action"] = sampled_parsed.get("action") if sampled_parsed else None
                item["sampling_action_match"] = bool(sampled_parsed and sampled_parsed.get("action") == probe["expected_action"])
            probe_results.append(item)

        def summarize_first(items):
            by_category = {}
            for category in sorted({x["category"] for x in items}):
                group = [x for x in items if x["category"] == category]
                by_category[category] = {
                    "records": len(group),
                    "mean_expected_first_token_probability": sum(x["expected_first_token_probability"] for x in group) / len(group),
                    "mean_expected_first_token_rank": sum(x["expected_first_token_rank"] for x in group) / len(group),
                    "top1_expected_first_token_count": sum(x["expected_first_token_rank"] == 1 for x in group)
                }
            return by_category

        action_cases = [x for x in probe_results if "expected_action" in x]
        report["models"][label] = {
            "checkpoint_config": cfg,
            "training_split_fit": train_diag,
            "validation_split_fit": valid_diag,
            "first_completion_token": {
                "training_by_category": summarize_first(first_train),
                "validation_by_category": summarize_first(first_valid),
                "training_examples": first_train,
                "validation_examples": first_valid
            },
            "seen_training_question_generations": seen_generations,
            "independent_probe_generations": probe_results,
            "retrieval_probe_summary": {
                "cases": len(action_cases),
                "greedy_valid_json_actions": sum(x["greedy_valid_action"] for x in action_cases),
                "greedy_correct_actions": sum(x["greedy_action_match"] for x in action_cases),
                "sampling_valid_json_actions": sum(x["sampling_valid_action"] for x in action_cases),
                "sampling_correct_actions": sum(x["sampling_action_match"] for x in action_cases)
            }
        }

    report["diagnostic_questions"] = [
        "Does the fine-tuned checkpoint fit training completions but fail on validation?",
        "Does it assign probability to the correct first completion token?",
        "Can it reproduce any examples it directly saw during training?",
        "Does sampling help compared with greedy decoding?",
        "Are failures concentrated in retrieval JSON or also ordinary answers?"
    ]
    report["interpretation_limits"] = [
        "This is a diagnostic, not a new training run.",
        "Token loss and first-token probability do not establish semantic correctness.",
        "The ten independent probes are a small diagnostic set, not the reserved final evaluation.",
        "No experimental records are promoted into the permanent corpus."
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "experimental-learning-diagnostic-v1.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": "completed",
        "models": {
            label: {
                "train_loss": value["training_split_fit"]["metrics"]["loss_per_completion_token"],
                "validation_loss": value["validation_split_fit"]["metrics"]["loss_per_completion_token"],
                "retrieval": value["retrieval_probe_summary"]
            } for label, value in report["models"].items()
        },
        "report": "experimental-learning-diagnostic-v1.json"
    }, indent=2), flush=True)

if __name__ == "__main__":
    main()
