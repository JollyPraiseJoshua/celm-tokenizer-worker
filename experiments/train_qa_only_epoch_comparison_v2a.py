#!/usr/bin/env python3
"""Controlled CELM QA-only epoch comparison: snapshots at epochs 1, 3 and 5."""
from __future__ import annotations
import json, math, os, random
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer

from train_celm_neural_network import CELMTinyGPT
from celm_prompt_format import build_answer_prompt

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("CELM_V2A_DATA_DIR", "experimental-learning-v2a"))
TOKENIZER_PATH = Path(os.getenv("CELM_TOKENIZER", "tokenizer-artifact/celm-tokenizer.json"))
BASE_CHECKPOINT = Path(os.getenv("CELM_BASE_CHECKPOINT", "neural-network-artifact/celm-neural-network.pt"))
OUT = Path(os.getenv("CELM_EPOCH_OUTPUT", "qa-epoch-comparison-output"))
SEED = 20261217
BATCH = 8
LR = 0.00005
IGNORE = -100
SNAPSHOT_EPOCHS = (1, 3, 5)

class Rows(Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, index): return self.rows[index]

def load_jsonl(path):
    result = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip(): continue
        row = json.loads(line)
        for key in ("source_id", "prompt", "completion"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise RuntimeError(f"{path}:{line_no}: missing/empty {key}")
        if row.get("source_content_type") != "qa":
            raise RuntimeError(f"{path}:{line_no}: non-QA record found")
        result.append(row)
    return result

def encode(rows, tokenizer, seq_len, pad_id, eos_id, split):
    encoded, target_tokens, max_len = [], 0, 0
    ids_seen = set()
    for row in rows:
        if row["source_id"] in ids_seen:
            raise RuntimeError(f"Duplicate source_id in {split}: {row['source_id']}")
        ids_seen.add(row["source_id"])
        prompt_ids = tokenizer.encode(build_answer_prompt(row["prompt"])).ids
        completion_ids = tokenizer.encode(row["completion"]).ids
        if not prompt_ids or not completion_ids:
            raise RuntimeError(f"Empty token sequence in {split}: {row['source_id']}")
        if len(prompt_ids) >= seq_len:
            raise RuntimeError(f"Prompt exceeds context in {split}: {row['source_id']}")
        keep = seq_len - len(prompt_ids) - 1
        if len(completion_ids) > keep:
            raise RuntimeError(f"Answer would be truncated in {split}: {row['source_id']}")
        full = prompt_ids + completion_ids + [eos_id]
        x = full[:-1]
        y = [IGNORE] * (len(prompt_ids)-1) + completion_ids + [eos_id]
        pad = seq_len - len(x)
        x += [pad_id] * pad
        y += [IGNORE] * pad
        if len(x) != seq_len or len(y) != seq_len:
            raise RuntimeError("Bad sequence/label length.")
        encoded.append((torch.tensor(x,dtype=torch.long),torch.tensor(y,dtype=torch.long)))
        target_tokens += len(completion_ids)+1
        max_len = max(max_len, len(full))
    if not encoded: raise RuntimeError(f"No usable {split} examples.")
    return encoded, {"records":len(encoded),"target_tokens_including_eos":target_tokens,"max_sequence_tokens":max_len,"truncated_answers":0}

def evaluate(model, loader, device):
    model.eval(); total=0.0; count=0
    with torch.no_grad():
        for x,y in loader:
            logits=model(x.to(device))
            loss=nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),y.to(device).reshape(-1),ignore_index=IGNORE,reduction="sum")
            total += float(loss.item()); count += int(y.ne(IGNORE).sum().item())
    if not count: raise RuntimeError("No validation target tokens.")
    mean=total/count
    return {"loss_per_completion_token":mean,"perplexity":math.exp(mean) if mean<80 else None,"completion_tokens":count}

def generate(model, tokenizer, question, seq_len, eos_id, max_new=80):
    prompt=build_answer_prompt(question)
    prefix=tokenizer.encode(prompt).ids
    if not prefix or len(prefix)>=seq_len: raise RuntimeError("Probe prompt exceeds context.")
    out=list(prefix)
    model.eval()
    with torch.no_grad():
        for _ in range(max_new):
            logits=model(torch.tensor([out[-seq_len:]],dtype=torch.long))[0,-1]
            if not torch.isfinite(logits).all(): raise RuntimeError("Non-finite generation logits.")
            nxt=int(logits.argmax().item())
            if nxt==eos_id: break
            out.append(nxt)
    continuation=out[len(prefix):]
    return {"answer":tokenizer.decode(continuation).strip(),"generated_tokens":len(continuation),"ended_with_eos":len(continuation)<max_new}

def main():
    random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(2)
    for p in (DATA_DIR/"train.jsonl", DATA_DIR/"validation.jsonl", TOKENIZER_PATH, BASE_CHECKPOINT):
        if not p.is_file(): raise RuntimeError(f"Missing required input: {p}")
    train_rows=load_jsonl(DATA_DIR/"train.jsonl")
    valid_rows=load_jsonl(DATA_DIR/"validation.jsonl")
    if len(train_rows)!=320 or len(valid_rows)!=80: raise RuntimeError(f"Expected 320/80 records; got {len(train_rows)}/{len(valid_rows)}")
    train_ids={r["source_id"] for r in train_rows}; valid_ids={r["source_id"] for r in valid_rows}
    train_questions={r["prompt"].strip().casefold() for r in train_rows}
    valid_questions={r["prompt"].strip().casefold() for r in valid_rows}
    if train_ids & valid_ids or train_questions & valid_questions: raise RuntimeError("Train/validation leakage detected.")
    tokenizer=Tokenizer.from_file(str(TOKENIZER_PATH))
    checkpoint=torch.load(BASE_CHECKPOINT,map_location="cpu",weights_only=True)
    cfg=checkpoint["config"]
    if cfg.get("tokenizer_version")!="celm-byte-bpe-0.3": raise RuntimeError("Base checkpoint/tokenizer version mismatch.")
    if tokenizer.get_vocab_size()!=int(cfg["vocab_size"]): raise RuntimeError("Tokenizer vocabulary mismatch.")
    pad_id=tokenizer.token_to_id("<|pad|>"); eos_id=tokenizer.token_to_id("<|eos|>")
    if pad_id!=int(cfg["pad_token_id"]) or eos_id!=int(cfg["eos_token_id"]): raise RuntimeError("Special token mismatch.")
    seq_len=int(cfg["sequence_length"])
    train_data,train_audit=encode(train_rows,tokenizer,seq_len,pad_id,eos_id,"train")
    valid_data,valid_audit=encode(valid_rows,tokenizer,seq_len,pad_id,eos_id,"validation")
    train_loader=DataLoader(Rows(train_data),batch_size=BATCH,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(SEED))
    valid_loader=DataLoader(Rows(valid_data),batch_size=BATCH,shuffle=False,num_workers=0)
    device=torch.device("cpu")
    model=CELMTinyGPT(int(cfg["vocab_size"]),seq_len,pad_id,int(cfg["width"]),int(cfg["layers"]),int(cfg["heads"]))
    original_state={k:v.detach().clone() for k,v in checkpoint["state_dict"].items()}
    model.load_state_dict(original_state,strict=True); model.to(device)
    initial_validation=evaluate(model,valid_loader,device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.01)
    probes=[
      "Why does a metal spoon feel colder than a wooden spoon in the same room?",
      "What is the difference between correlation and causation?",
      "Explain recursion to a beginner using one simple analogy.",
      "Give exactly two reasons software needs documentation.",
      "How does evaporation contribute to the water cycle?"
    ]
    OUT.mkdir(parents=True,exist_ok=True)
    history=[]; snapshots={}
    for epoch in range(1,6):
        model.train(); loss_sum=0.0; steps=0; targets=0
        for x,y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits=model(x.to(device))
            loss=nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),y.to(device).reshape(-1),ignore_index=IGNORE)
            if not torch.isfinite(loss): raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            loss_sum+=float(loss.item()); steps+=1; targets+=int(y.ne(IGNORE).sum())
        val=evaluate(model,valid_loader,device)
        entry={"epoch":epoch,"mean_train_batch_loss":loss_sum/max(steps,1),"validation":val,"optimizer_steps":steps,"training_target_tokens":targets}
        history.append(entry); print(json.dumps(entry),flush=True)
        if epoch in SNAPSHOT_EPOCHS:
            name=f"celm-qa-only-epoch-{epoch}.pt"
            torch.save({"state_dict":model.state_dict(),"config":cfg,"base_checkpoint":"original celm-neural-network.pt","experiment":"CELM experimental learning v2-A direct QA only","epoch":epoch,"tokenizer_version":"celm-byte-bpe-0.3"},OUT/name)
            generations=[{"question":q,**generate(model,tokenizer,q,seq_len,eos_id)} for q in probes]
            snapshots[str(epoch)]={"checkpoint":name,"validation":val,"generation_probes":generations}
    report={
      "experiment":"CELM experimental learning v2-A: direct QA epoch comparison",
      "status":"completed","created_at_utc":datetime.now(timezone.utc).isoformat(),
      "dataset":{"train_records":len(train_rows),"validation_records":len(valid_rows),"train_content_type":"qa","validation_content_type":"qa","instruction_qa_included":False,"train_validation_id_overlap":0,"train_validation_question_overlap":0},
      "tokenizer":{"version":"celm-byte-bpe-0.3","vocab_size":tokenizer.get_vocab_size(),"retrained":False},
      "base_checkpoint":"original full-corpus checkpoint run 49626657243; each epoch snapshot descends from the same initial weights via one controlled 5-epoch trajectory",
      "training":{"epochs_run":5,"snapshots_at_epochs":[1,3,5],"batch_size":BATCH,"learning_rate":LR,"sequence_length":seq_len,"seed":SEED,"initial_validation":initial_validation,"history":history,"train_encoding_audit":train_audit,"validation_encoding_audit":valid_audit},
      "snapshots":snapshots,
      "isolation":{"supabase_writes":False,"main_corpus_modified":False,"base_checkpoint_modified":False,"retrieval_control_included":False,"reserved_101_evaluation_records_read":False,"validation_records_used_for_training":False},
      "limitations":["Automated screening and general review are not a complete independent fact-check of every record.","Validation loss does not establish factual correctness or general intelligence.","Five short free-generation probes are diagnostic only; they are not the reserved final evaluation."]
    }
    (OUT/"qa-epoch-comparison-report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"result":"success","snapshots":list(snapshots),"initial_validation_loss":initial_validation["loss_per_completion_token"],"validation_losses":{k:v["validation"]["loss_per_completion_token"] for k,v in snapshots.items()}},indent=2),flush=True)

if __name__=="__main__": main()
