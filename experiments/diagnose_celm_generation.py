#!/usr/bin/env python3
"""Read-only CELM checkpoint/generation diagnostic. Never reads the protected test split."""
import json, os, random, re
from pathlib import Path
import torch
from tokenizers import Tokenizer
from supabase import create_client
from train_celm_combined_general_qa import (
    TinyGPT, fetch_dataset, qa_pairs, generate, required, SEQ_LEN,
    PAD_ID, EOS_ID, QA_DATASET_ID, BUCKET, TOKENIZER_PATH
)

ARTIFACT = Path(os.getenv("CELM_BASELINE_DIR", "baseline"))
OUT = Path(os.getenv("CELM_DIAGNOSTIC_OUTPUT_DIR", "diagnostic-output"))
SEED = 20261211

def sample_generate(model, tokenizer, question, temperature=0.8, top_k=40, repetition_penalty=1.15):
    model.eval()
    prompt_ids = tokenizer.encode("Question: " + question + "\\nAnswer:").ids[-SEQ_LEN:]
    generated = list(prompt_ids)
    ended = False
    with torch.no_grad():
        for _ in range(96):
            ids = torch.tensor([generated[-SEQ_LEN:]], dtype=torch.long)
            logits = model(ids)[0, -1].float()
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite logits.")
            # Penalize already generated continuation tokens, not the prompt.
            for token_id in set(generated[len(prompt_ids):]):
                if logits[token_id] > 0: logits[token_id] /= repetition_penalty
                else: logits[token_id] *= repetition_penalty
            logits = logits / temperature
            values, indices = torch.topk(logits, min(top_k, logits.numel()))
            filtered = torch.full_like(logits, float("-inf"))
            filtered[indices] = values
            probs = torch.softmax(filtered, dim=-1)
            nxt = int(torch.multinomial(probs, 1).item())
            if nxt == EOS_ID:
                ended = True
                break
            generated.append(nxt)
    continuation = generated[len(prompt_ids):]
    answer = tokenizer.decode(continuation).strip()
    return {
        "answer": answer, "tokens": len(continuation), "ended_with_eos": ended,
        "unique_token_ratio": len(set(continuation))/max(1,len(continuation)),
        "visible_characters": sum(ch.isalnum() for ch in answer),
        "repeated_4grams": repeated_ngrams(answer)
    }

def repeated_ngrams(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    grams = [tuple(words[i:i+4]) for i in range(max(0,len(words)-3))]
    return sum(1 for g in set(grams) if grams.count(g)>1)

def main():
    random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    checkpoint_path = ARTIFACT / "celm-combined-best-checkpoint.pt"
    tokenizer_path = ARTIFACT / "celm-tokenizer.json"
    if not checkpoint_path.exists() or not tokenizer_path.exists():
        raise RuntimeError("Baseline checkpoint/tokenizer artifact files are missing.")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size()!=19474 or tokenizer.token_to_id("<|pad|>")!=PAD_ID or tokenizer.token_to_id("<|eos|>")!=EOS_ID:
        raise RuntimeError("Tokenizer vocabulary or special-token IDs mismatch.")
    checkpoint = torch.load(checkpoint_path,map_location="cpu",weights_only=False)
    cfg=checkpoint["config"]
    model=TinyGPT(cfg["vocab_size"],cfg["sequence_length"],width=cfg["width"],layers=cfg["layers"],heads=cfg["heads"])
    model.load_state_dict(checkpoint["state_dict"])
    client=create_client(required("SUPABASE_URL"),required("SUPABASE_SERVICE_ROLE_KEY"))
    train_rows,val_rows=fetch_dataset(client,QA_DATASET_ID)
    train_pairs,_=qa_pairs(train_rows); val_pairs,_=qa_pairs(val_rows)
    rng=random.Random(SEED); rng.shuffle(train_pairs); rng.shuffle(val_pairs)
    seen=train_pairs[:8]; unseen=val_pairs[:24]
    probes=[
      "What is a tokenizer?",
      "Why should raw data be retained before cleaning?",
      "How do you calculate average speed for 180 kilometres in three hours?",
      "Why is binary search unsuitable for an unsorted list?",
      "Explain why plants need water and sunlight.",
      "What is the difference between a cause and a correlation?",
      "How would you plan a simple school library database?",
      "A phone battery drains quickly. What should be investigated?"
    ]
    rows=[]
    for group,items in [("seen_training",seen),("unseen_validation",unseen)]:
      for q,a in items:
        rows.append({"group":group,"question":q,"reference_answer":a,
          "greedy":generate(model,tokenizer,q),
          "sampled":sample_generate(model,tokenizer,q)})
    for q in probes:
      rows.append({"group":"cross_domain_probe","question":q,
        "greedy":generate(model,tokenizer,q),
        "sampled":sample_generate(model,tokenizer,q)})
    report={
      "experiment":"CELM baseline generation diagnostic",
      "checkpoint":"combined pilot best checkpoint",
      "architecture":cfg,
      "tokenizer_vocab_size":tokenizer.get_vocab_size(),
      "data_safety":{"protected_101_record_test_read":False,"database_written":False,
        "training_performed":False},
      "counts":{"seen_training":len(seen),"unseen_validation":len(unseen),"cross_domain":len(probes)},
      "generation_settings":{"greedy":"argmax","sampling":{"temperature":0.8,"top_k":40,"repetition_penalty":1.15}},
      "results":rows,
      "limitations":["Validation questions are not the protected final test set.",
        "Sampling can improve variety but cannot establish factual correctness.",
        "This diagnostic does not train or modify model weights."]
    }
    (OUT/"celm-generation-diagnostic.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\\n",encoding="utf-8")
    print(json.dumps({"status":"completed","counts":report["counts"],"report":"celm-generation-diagnostic.json"}),flush=True)

if __name__=="__main__":
    main()
