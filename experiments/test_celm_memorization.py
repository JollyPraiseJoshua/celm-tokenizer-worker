#!/usr/bin/env python3
"""Controlled CELM memorization test: can the existing TinyGPT learn eight fixed Q&A pairs?"""
from __future__ import annotations
import json, math, os, random
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from supabase import create_client
from tokenizers import Tokenizer

from experiments.train_answer_only_v3 import TinyGPT, required, PAD_ID, EOS_ID, IGNORE_ID

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("CELM_MEMORIZATION_OUTPUT_DIR", str(ROOT / "memorization-output")))
BUCKET = "celm-tokenizer-artifacts"
TOKENIZER_PATH = "celm-byte-bpe-0.1-dev/ba64d4716f14f401a63b9bf6571317b183df5d50111269af40cfedb7eb027f06/celm-tokenizer.json"
SEQ_LEN = 96
EPOCHS = 60
SEED = 20261210

PAIRS = [
    ("What is a tokenizer?", "A tokenizer splits text into smaller units called tokens."),
    ("What is photosynthesis?", "Photosynthesis is the process plants use to turn light, water, and carbon dioxide into food."),
    ("What is an algorithm?", "An algorithm is a clear sequence of steps for solving a problem."),
    ("What is evaporation?", "Evaporation is the change of a liquid into a gas at its surface."),
    ("What is a database?", "A database is an organized collection of information that can be stored and retrieved."),
    ("What is equality?", "Equality means giving people the same rights, status, and opportunities."),
    ("What is average speed?", "Average speed is the total distance travelled divided by the total time taken."),
    ("Why do we use evidence?", "We use evidence to support claims and help decide whether they are reliable.")
]

def build_batch(tokenizer):
    xs, ys, prompts = [], [], []
    for question, answer in PAIRS:
        prompt = "Question: " + question + "\nAnswer:"
        prompt_ids = tokenizer.encode(prompt).ids
        answer_ids = tokenizer.encode(" " + answer).ids
        if not prompt_ids or not answer_ids:
            raise RuntimeError("A controlled example tokenized to an empty sequence.")
        if len(prompt_ids) + len(answer_ids) + 1 > SEQ_LEN:
            raise RuntimeError("A controlled example exceeds the test sequence length.")
        ids = prompt_ids + answer_ids + [EOS_ID]
        labels = [IGNORE_ID] * (len(prompt_ids) - 1) + ids[len(prompt_ids):]
        x = ids[:-1]
        y = labels[:len(x)]
        pad = SEQ_LEN - len(x)
        x += [PAD_ID] * pad
        y += [IGNORE_ID] * pad
        xs.append(x)
        ys.append(y)
        prompts.append(prompt)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long), prompts

def generate(model, tokenizer, prompt):
    model.eval()
    ids = tokenizer.encode(prompt).ids[-SEQ_LEN:]
    generated = list(ids)
    ended = False
    with torch.no_grad():
        for _ in range(80):
            context = torch.tensor([generated[-SEQ_LEN:]], dtype=torch.long)
            logits = model(context)[0, -1]
            next_id = int(logits.argmax().item())
            if next_id == EOS_ID:
                ended = True
                break
            generated.append(next_id)
    answer_ids = generated[len(ids):]
    return {"answer": tokenizer.decode(answer_ids), "generated_tokens": len(answer_ids),
            "unique_token_ratio": len(set(answer_ids)) / max(1, len(answer_ids)),
            "ended_with_eos": ended}

def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))
    raw = client.storage.from_(BUCKET).download(TOKENIZER_PATH)
    tokenizer_path = OUT / "celm-tokenizer.json"
    tokenizer_path.write_bytes(raw)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() != 19474:
        raise RuntimeError("Unexpected tokenizer vocabulary.")
    if tokenizer.token_to_id("<|pad|>") != PAD_ID or tokenizer.token_to_id("<|eos|>") != EOS_ID:
        raise RuntimeError("Special token IDs do not match the CELM tokenizer.")
    x, y, prompts = build_batch(tokenizer)
    model = TinyGPT(tokenizer.get_vocab_size(), SEQ_LEN, width=128, layers=2, heads=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.0)
    def loss_value():
        model.eval()
        with torch.no_grad():
            logits = model(x)
            return float(nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                ignore_index=IGNORE_ID).item())
    initial_loss = loss_value()
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1),
            ignore_index=IGNORE_ID)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss in controlled memorization test.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            current = loss_value()
            history.append({"epoch": epoch, "train_loss": current,
                            "perplexity": math.exp(current) if current < 80 else None})
            print(json.dumps(history[-1]), flush=True)
    final_loss = loss_value()
    generations = [{"question": q, "reference_answer": a,
                    "generation": generate(model, tokenizer, p)}
                   for (q, a), p in zip(PAIRS, prompts)]
    report = {
        "experiment": "CELM controlled eight-example memorization test",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_vocab_size": tokenizer.get_vocab_size(),
        "architecture": {"name": "TinyGPT", "width": 128, "layers": 2, "heads": 4},
        "sequence_length": SEQ_LEN, "examples": len(PAIRS), "epochs": EPOCHS,
        "optimizer": "AdamW", "learning_rate": 5e-4, "weight_decay": 0.0,
        "initial_train_loss": initial_loss, "final_train_loss": final_loss,
        "loss_reduction_ratio": final_loss / initial_loss if initial_loss else None,
        "history": history, "seen_example_generations": generations,
        "supabase_database_rows_read": False, "supabase_database_written": False,
        "held_out_101_record_set_read": False,
        "note": "This deliberately tests memorization on eight fixed examples only. It does not measure generalization or factual reliability."
    }
    (OUT / "celm-memorization-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "completed", "initial_train_loss": initial_loss,
                      "final_train_loss": final_loss,
                      "loss_reduction_ratio": report["loss_reduction_ratio"]}), flush=True)

if __name__ == "__main__":
    main()
