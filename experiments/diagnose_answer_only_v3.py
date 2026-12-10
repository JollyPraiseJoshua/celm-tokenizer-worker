#!/usr/bin/env python3
"""Diagnose the existing CELM v3 checkpoint on the reusable validation split."""
from __future__ import annotations
import json, math, os, random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer
from supabase import create_client

from train_answer_only_v3 import (
    TinyGPT, Examples, load_records, make_examples, required, SEQ_LEN,
    PAD_ID, EOS_ID, IGNORE_ID
)

ARTIFACT_DIR = Path(os.getenv("CELM_CHECKPOINT_DIR", "previous-model"))
OUT = Path(os.getenv("CELM_DIAGNOSTIC_OUTPUT_DIR", "diagnostic-output"))
SEED = 20261211

def batch_metrics(model, loader, tokenizer):
    total_loss = 0.0
    token_count = 0
    top1 = top5 = 0
    first_top1 = first_top5 = first_count = 0
    entropy_sum = 0.0
    predicted_first = {}
    actual_first = {}
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            flat_logits, flat_y = logits.reshape(-1, logits.size(-1)), y.reshape(-1)
            mask = flat_y.ne(IGNORE_ID)
            chosen = flat_logits[mask]
            targets = flat_y[mask]
            total_loss += float(torch.nn.functional.cross_entropy(
                chosen, targets, reduction="sum").item())
            token_count += int(targets.numel())
            pred = chosen.argmax(dim=-1)
            top1 += int(pred.eq(targets).sum().item())
            top5 += int(chosen.topk(5, dim=-1).indices.eq(targets[:, None]).any(dim=-1).sum().item())
            probs = torch.softmax(chosen, dim=-1)
            entropy_sum += float((-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)).sum().item())
            for row_logits, row_y in zip(logits, y):
                positions = torch.nonzero(row_y.ne(IGNORE_ID), as_tuple=False).flatten()
                if positions.numel():
                    pos = int(positions[0])
                    actual = int(row_y[pos].item())
                    predicted = int(row_logits[pos].argmax().item())
                    first_count += 1
                    first_top1 += int(predicted == actual)
                    first_top5 += int(actual in row_logits[pos].topk(5).indices.tolist())
                    predicted_first[predicted] = predicted_first.get(predicted, 0) + 1
                    actual_first[actual] = actual_first.get(actual, 0) + 1
    def decode_counts(counts):
        return [{"token_id": i, "token": tokenizer.decode([i]), "count": n}
                for i, n in sorted(counts.items(), key=lambda item: item[1], reverse=True)[:12]]
    return {
        "supervised_answer_tokens": token_count,
        "answer_loss_per_token": total_loss / max(token_count, 1),
        "perplexity": math.exp(total_loss / token_count) if token_count and total_loss/token_count < 80 else None,
        "token_top1_accuracy": top1 / max(token_count, 1),
        "token_top5_accuracy": top5 / max(token_count, 1),
        "first_answer_token_examples": first_count,
        "first_answer_token_top1_accuracy": first_top1 / max(first_count, 1),
        "first_answer_token_top5_accuracy": first_top5 / max(first_count, 1),
        "mean_predictive_entropy_nats": entropy_sum / max(token_count, 1),
        "most_common_actual_first_tokens": decode_counts(actual_first),
        "most_common_predicted_first_tokens": decode_counts(predicted_first),
    }

def generate(model, tokenizer, question, mode):
    model.eval()
    prompt_ids = tokenizer.encode("Question: " + question + "\nAnswer:").ids[-SEQ_LEN:]
    generated = list(prompt_ids)
    ended = False
    rng = torch.Generator(device="cpu").manual_seed(SEED + len(question))
    with torch.no_grad():
        for _ in range(96):
            context = torch.tensor([generated[-SEQ_LEN:]], dtype=torch.long)
            logits = model(context)[0, -1].clone()
            if mode == "top_k_sampling":
                logits = logits / 0.8
                for token_id in set(generated[len(prompt_ids):]):
                    if logits[token_id] < 0:
                        logits[token_id] *= 1.15
                    else:
                        logits[token_id] /= 1.15
                values, indices = torch.topk(logits, k=min(40, logits.numel()))
                probs = torch.softmax(values, dim=-1)
                next_id = int(indices[torch.multinomial(probs, 1, generator=rng)].item())
            else:
                next_id = int(logits.argmax().item())
            if next_id == EOS_ID:
                ended = True
                break
            generated.append(next_id)
    continuation = generated[len(prompt_ids):]
    return {
        "answer": tokenizer.decode(continuation),
        "generated_tokens": len(continuation),
        "unique_token_ratio": len(set(continuation)) / max(len(continuation), 1),
        "ended_with_eos": ended,
        "hit_generation_limit": not ended and len(continuation) >= 96,
    }

def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    checkpoint_path = ARTIFACT_DIR / "celm-tiny-lm.pt"
    tokenizer_path = ARTIFACT_DIR / "celm-tokenizer.json"
    if not checkpoint_path.exists() or not tokenizer_path.exists():
        raise RuntimeError("Downloaded v3 checkpoint/tokenizer files are missing.")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = TinyGPT(config["vocab_size"], config["sequence_length"],
                    width=config["width"], layers=config["layers"], heads=config["heads"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))
    train_pairs, valid_pairs, fetched, skipped, formats = load_records(client)
    train_examples = make_examples(tokenizer, train_pairs)
    valid_examples = make_examples(tokenizer, valid_pairs)
    train_loader = DataLoader(Examples(train_examples), batch_size=8, shuffle=False)
    valid_loader = DataLoader(Examples(valid_examples), batch_size=8, shuffle=False)
    train_metrics = batch_metrics(model, train_loader, tokenizer)
    valid_metrics = batch_metrics(model, valid_loader, tokenizer)
    probes = [
        "What is a tokenizer?",
        "Why should raw data be retained before cleaning?",
        "How do you calculate the average speed if a journey covers 180 kilometres in three hours?",
        "Why is binary search unsuitable for an unsorted list?",
    ]
    generations = []
    for question in probes:
        generations.append({
            "question": question,
            "greedy": generate(model, tokenizer, question, "greedy"),
            "top_k_sampling": generate(model, tokenizer, question, "top_k_sampling"),
        })
    seen_question_probes = [{"question": q, "reference_answer": a,
        "greedy": generate(model, tokenizer, q, "greedy")} for q, a in train_pairs[:8]]
    report = {
        "experiment": "CELM v3 train-versus-validation diagnostic",
        "checkpoint": "run 48380044766 artifact celm-answer-only-model-v3",
        "validation_split_only": True,
        "held_out_101_record_test_set_read": False,
        "database_write_performed": False,
        "records_fetched_for_split_selection": fetched,
        "training_pairs_selected": len(train_pairs),
        "validation_pairs_selected": len(valid_pairs),
        "skipped_unparseable": skipped,
        "parsed_format_counts": formats,
        "training_examples_evaluated": len(train_examples),
        "validation_examples_evaluated": len(valid_examples),
        "tokenizer_vocab_size": tokenizer.get_vocab_size(),
        "training_metrics": train_metrics,
        "validation_metrics": valid_metrics,
        "seen_training_question_probes": seen_question_probes,
        "unseen_validation_question_generation": generations,
        "interpretation_note": "Validation token accuracy/loss measures next-token fit, not factual correctness. Sampling is diagnostic, not a model-quality guarantee."
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "celm-v3-diagnostic-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status":"completed","training_examples":len(train_examples),
                      "validation_examples":len(valid_examples),
                      "training_answer_loss_per_token":train_metrics["answer_loss_per_token"],
                      "validation_answer_loss_per_token":valid_metrics["answer_loss_per_token"],
                      "validation_first_answer_token_top1_accuracy":valid_metrics["first_answer_token_top1_accuracy"],
                      "report":"celm-v3-diagnostic-report.json"}, indent=2), flush=True)

if __name__ == "__main__":
    main()
