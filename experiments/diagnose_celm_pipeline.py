#!/usr/bin/env python3
"""Read-only diagnostics for CELM's original full-corpus checkpoint."""
from __future__ import annotations
import json, math
from pathlib import Path
import torch
from tokenizers import Tokenizer
from train_celm_neural_network import CELMTinyGPT

TOKENIZER = Path("tokenizer-artifact/celm-tokenizer.json")
CHECKPOINT = Path("neural-network-artifact/celm-neural-network.pt")
OUT = Path("celm-pipeline-diagnostic-output")

def main():
    torch.set_num_threads(2)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    vocab = tokenizer.get_vocab_size()
    pad = tokenizer.token_to_id("<|pad|>")
    eos = tokenizer.token_to_id("<|eos|>")
    checks = {
        "tokenizer_vocab_size": vocab,
        "checkpoint_vocab_size": int(cfg["vocab_size"]),
        "vocab_match": vocab == int(cfg["vocab_size"]),
        "tokenizer_pad_id": pad,
        "checkpoint_pad_id": int(cfg["pad_token_id"]),
        "pad_match": pad == int(cfg["pad_token_id"]),
        "tokenizer_eos_id": eos,
        "checkpoint_eos_id": int(cfg["eos_token_id"]),
        "eos_match": eos == int(cfg["eos_token_id"]),
        "checkpoint_tokenizer_version": cfg.get("tokenizer_version"),
    }
    if not all([checks["vocab_match"], checks["pad_match"], checks["eos_match"]]):
        raise RuntimeError("Tokenizer/checkpoint metadata mismatch: " + json.dumps(checks))
    samples = [
        "CELM tokenizer round-trip: punctuation, numbers 123, and Unicode café.",
        "Question: What is photosynthesis?\nAnswer: Photosynthesis is the process by which plants use light energy.",
        '{"action":"search_web","query":"current USD to UGX exchange rate"}',
        "The quick brown fox jumps over the lazy dog."
    ]
    round_trips = []
    for value in samples:
        ids = tokenizer.encode(value).ids
        decoded = tokenizer.decode(ids)
        round_trips.append({
            "input": value, "token_count": len(ids),
            "decoded": decoded, "exact_match": decoded == value,
            "token_ids_preview": ids[:24],
        })
    model = CELMTinyGPT(
        vocab_size=vocab, seq_len=int(cfg["sequence_length"]), pad_id=pad,
        width=int(cfg["width"]), layers=int(cfg["layers"]), heads=int(cfg["heads"])
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    probes = [
        ("legacy_question_answer", "Question: What is photosynthesis?\nAnswer:"),
        ("compact_answer", "CELM|Q:What is photosynthesis?|A:"),
        ("legacy_retrieval", "Question: What is the current exchange rate between USD and UGX?\nEvidence: none\nChoose the next action."),
        ("compact_retrieval", "CELM|Q:What is the current exchange rate between USD and UGX?|E:none|JSON:"),
    ]
    generations = []
    for name, prompt in probes:
        ids = tokenizer.encode(prompt).ids
        if len(ids) > int(cfg["sequence_length"]):
            generations.append({"name": name, "error": "prompt_exceeds_context", "prompt_tokens": len(ids)})
            continue
        x = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            logits = model(x)[0, -1]
            probs = torch.softmax(logits.float(), dim=-1)
            values, indices = torch.topk(probs, k=8)
        top = [{"id": int(i), "token": tokenizer.decode([int(i)]), "probability": float(p)}
               for p, i in zip(values, indices)]
        output = list(ids)
        ended = False
        with torch.no_grad():
            for _ in range(64):
                context = torch.tensor([output[-int(cfg["sequence_length"]):]], dtype=torch.long)
                next_id = int(model(context)[0, -1].argmax().item())
                if next_id == eos:
                    ended = True
                    break
                output.append(next_id)
        continuation = output[len(ids):]
        generations.append({
            "name": name, "prompt": prompt, "prompt_tokens": len(ids),
            "top_next_tokens": top, "greedy_output": tokenizer.decode(continuation),
            "generated_tokens": len(continuation), "ended_with_eos": ended,
            "unique_token_ratio": len(set(continuation)) / max(1, len(continuation)),
        })
    report = {
        "experiment": "CELM base checkpoint tokenizer and prompt-format diagnostic",
        "read_only": True, "supabase_accessed": False, "database_writes": False,
        "reserved_101_evaluation_records_accessed": False,
        "checkpoint_config": cfg, "compatibility_checks": checks,
        "tokenizer_round_trip": round_trips,
        "all_round_trips_exact": all(x["exact_match"] for x in round_trips),
        "generation_comparison": generations,
        "interpretation": "Compare legacy Question/Answer and Evidence/Choose-the-next-action prefixes against compact CELM prefixes. This is a diagnostic only; it does not train or promote a model."
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "celm-pipeline-diagnostic-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": "completed", "compatibility_checks": checks,
        "all_round_trips_exact": report["all_round_trips_exact"],
        "generation_names": [x["name"] for x in generations],
        "report": "celm-pipeline-diagnostic-report.json"
    }, indent=2), flush=True)

if __name__ == "__main__":
    main()
