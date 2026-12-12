#!/usr/bin/env python3
"""Fine-tune CELM's existing corpus-trained model on retrieval actions derived from approved Q&A rows.

The model is first pretrained on the approved general corpus and fine-tuned on approved Q&A
by train_celm_combined_general_qa.py. This stage then teaches that same model to emit SEARCH
or ANSWER decisions using question/evidence examples derived from those Q&A rows.
The protected final test split is never read.
"""
from __future__ import annotations
import json, os, random, re, sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from supabase import create_client
from tokenizers import Tokenizer

from experiments.train_answer_only_v3 import TinyGPT, parse_qa
from experiments.train_celm_retrieval_controller import (
    ControlDataset, build_control_prompt, loss_for, generate,
    PAD_ID, EOS_ID, SEQ_LEN, IGNORE_ID, build_examples,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("CELM_INTEGRATED_OUTPUT_DIR", str(ROOT / "integrated-retrieval-output")))
QA_DATASET_ID = "05ed0fa6-6e6f-42ad-80d9-415c87abbc8f"
BATCH_SIZE = 8
EPOCHS = int(os.getenv("CELM_INTEGRATED_CONTROL_EPOCHS", "4"))
SEED = 20261212

def required(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value

def fetch_qa_split(client, split):
    rows, offset, page_size = [], 0, 1000
    while True:
        response = (client.schema("celm").from_("training_examples")
            .select("id,text_content,content_hash,pretraining_split,review_status,quality_status")
            .eq("dataset_id", QA_DATASET_ID).eq("pretraining_split", split)
            .eq("review_status", "approved").eq("quality_status", "passed")
            .order("id").range(offset, offset + page_size - 1).execute())
        page = response.data or []
        rows.extend(page)
        if len(page) < page_size:
            break
        offset += page_size
    seen, pairs = set(), []
    for row in rows:
        digest = row.get("content_hash")
        if not isinstance(digest, str) or len(digest) != 64:
            raise RuntimeError(f"Q&A row {row.get('id')} has an invalid content hash.")
        if digest in seen:
            continue
        seen.add(digest)
        parsed = parse_qa(row.get("text_content"))
        if parsed:
            question, answer, _ = parsed
            pairs.append((question, answer))
    return pairs, len(rows)

def make_control_examples(pairs):
    examples = []
    for question, answer in pairs:
        # With no evidence, CELM must formulate the information it needs to retrieve.
        examples.append((question, [], "SEARCH: " + question.strip()))
        # When the corpus answer is present as evidence, CELM should stop searching.
        evidence = [" ".join(answer.split())[:900]]
        examples.append((question, evidence, "ANSWER: evidence is sufficient"))
    return examples

def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    client = create_client(required("SUPABASE_URL"), required("SUPABASE_SERVICE_ROLE_KEY"))
    train_pairs, train_rows = fetch_qa_split(client, "train")
    valid_pairs, valid_rows = fetch_qa_split(client, "validation")
    if len(train_pairs) < 100 or len(valid_pairs) < 50:
        raise RuntimeError(f"Insufficient approved Q&A: train={len(train_pairs)}, validation={len(valid_pairs)}")
    # Keep the complete approved Q&A training split; validation remains separate.
    corpus_train_examples = make_control_examples(train_pairs)
    corpus_valid_examples = make_control_examples(valid_pairs)
    synthetic_train_examples, synthetic_valid_examples = build_examples()
    # Keep the synthetic retrieval curriculum, but combine it with real approved
    # corpus-derived control examples in the same model-training stage.
    train_examples = corpus_train_examples + synthetic_train_examples
    valid_examples = corpus_valid_examples + synthetic_valid_examples
    random.Random(SEED).shuffle(train_examples)
    random.Random(SEED + 1).shuffle(valid_examples)
    tokenizer_path = Path(os.getenv("CELM_TOKENIZER_PATH", "combined-learning-output/celm-tokenizer.json"))
    checkpoint_path = Path(os.getenv("CELM_BASE_CHECKPOINT", "combined-learning-output/celm-combined-best.pt"))
    if not tokenizer_path.is_file() or not checkpoint_path.is_file():
        raise RuntimeError("The corpus-trained checkpoint or its persisted tokenizer is missing.")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if config.get("architecture") != "TinyGPT" or config.get("vocab_size") != tokenizer.get_vocab_size():
        raise RuntimeError("Base checkpoint and tokenizer do not match.")
    model = TinyGPT(vocab_size=config["vocab_size"], seq_len=config["sequence_length"],
        width=config["width"], layers=config["layers"], heads=config["heads"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    train_data = ControlDataset(tokenizer, train_examples)
    valid_data = ControlDataset(tokenizer, valid_examples)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_data, batch_size=BATCH_SIZE)
    initial = loss_for(model, valid_loader)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
    history, best, best_state = [], float("inf"), None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total, steps = 0.0, 0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                y.reshape(-1), ignore_index=IGNORE_ID)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite integrated retrieval-control loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.item()); steps += 1
        val_loss = loss_for(model, valid_loader)
        history.append({"epoch": epoch, "mean_train_batch_loss": total/max(steps,1),
            "validation_loss_per_action_token": val_loss})
        print(json.dumps(history[-1]), flush=True)
        if val_loss < best:
            best = val_loss
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("No best integrated retrieval checkpoint.")
    model.load_state_dict(best_state)
    diagnostics = []
    for question, evidence, expected in valid_examples[:120]:
        raw = generate(model, tokenizer, build_control_prompt(question, evidence), limit=40)
        match = re.match(r"^\s*(SEARCH|ANSWER)\s*:", raw, re.I)
        predicted = match.group(1).upper() if match else "INVALID"
        diagnostics.append({"expected": expected.split(":",1)[0], "predicted": predicted, "output": raw})
    valid_rate = sum(x["predicted"] != "INVALID" for x in diagnostics)/max(1,len(diagnostics))
    action_accuracy = sum(x["predicted"] == x["expected"] for x in diagnostics)/max(1,len(diagnostics))
    torch.save({"state_dict": model.state_dict(), "config": config,
        "training_stage": "corpus-integrated-retrieval-control",
        "base_checkpoint": str(checkpoint_path),
        "control_finetuning": {"epochs": EPOCHS, "learning_rate": 1e-5,
            "train_qa_records": len(train_pairs), "validation_qa_records": len(valid_pairs)}},
        OUT/"celm-integrated-retrieval.pt")
    report = {
        "experiment": "CELM corpus-integrated retrieval-control fine-tuning",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model_training": "Same TinyGPT checkpoint previously trained on approved general corpus and Q&A corpus.",
        "retrieval_supervision": "Combined approved-corpus Q&A-derived SEARCH/ANSWER examples plus the existing synthetic retrieval curriculum; train and validation splits remain separate.",
        "approved_qa_rows_read": {"train_raw": train_rows, "validation_raw": valid_rows},
        "qa_pairs_used": {"train": len(train_pairs), "validation": len(valid_pairs)},
        "control_examples": {"train": len(train_data), "validation": len(valid_data), "corpus_derived_train": len(corpus_train_examples), "corpus_derived_validation": len(corpus_valid_examples), "synthetic_train": len(synthetic_train_examples), "synthetic_validation": len(synthetic_valid_examples)},
        "initial_validation_loss": initial, "best_validation_loss": best,
        "epochs": EPOCHS, "generation_diagnostics": {"examples": len(diagnostics),
            "valid_action_format_rate": valid_rate, "action_accuracy": action_accuracy,
            "results": diagnostics},
        "data_safety": {"protected_final_test_set_read": False, "supabase_written": False,
            "original_corpus_rows_modified": False},
        "limitations": ["SEARCH targets use the question as the initial information need; later rounds must refine queries from retrieved evidence.", "General-corpus knowledge is retained through the base checkpoint trained before this retrieval-control stage.",
            "This measures protocol learning, not factual reasoning or reliable evidence sufficiency.",
            "Human review and live retrieval tests remain necessary."]
    }
    (OUT/"celm-integrated-retrieval-report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"status":"completed","train_qa_pairs":len(train_pairs),
        "validation_qa_pairs":len(valid_pairs),"valid_action_format_rate":valid_rate,
        "action_accuracy":action_accuracy,"best_validation_loss":best},indent=2),flush=True)

if __name__ == "__main__":
    try: main()
    except Exception as exc:
        print(f"CELM INTEGRATED RETRIEVAL TRAINING FAILED: {exc}",file=sys.stderr)
        raise
