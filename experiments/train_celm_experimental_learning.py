#!/usr/bin/env python3
"""Isolated CELM supervised experimental fine-tuning; does not read/write Supabase."""
from __future__ import annotations
import json, math, os, random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer
from celm_prompt_format import build_answer_prompt, build_controller_prompt, split_retrieval_prompt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments/data/experimental-learning-v1.jsonl"
TOKENIZER_PATH = Path(os.getenv("CELM_TOKENIZER", "tokenizer-artifact/celm-tokenizer.json"))
BASE_CHECKPOINT = Path(os.getenv("CELM_BASE_CHECKPOINT", "neural-network-artifact/celm-neural-network.pt"))
OUT = Path(os.getenv("CELM_EXPERIMENT_OUTPUT", "experimental-learning-output"))
SEED = 20261216
IGNORE = -100
EPOCHS = int(os.getenv("CELM_EXPERIMENT_EPOCHS", "12"))
BATCH = int(os.getenv("CELM_EXPERIMENT_BATCH_SIZE", "4"))
LR = float(os.getenv("CELM_EXPERIMENT_LR", "0.00005"))

class Examples(Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]

def load_rows():
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [r["id"] for r in rows]
    if len(rows) != 52 or len(ids) != len(set(ids)):
        raise RuntimeError(f"Expected 52 unique experimental records; got {len(rows)}.")
    for r in rows:
        if not all(isinstance(r.get(k), str) and r[k].strip() for k in ("id","category","prompt","completion")):
            raise RuntimeError(f"Malformed record: {r.get('id')}")
        if r["category"] == "retrieval_decision":
            action = json.loads(r["completion"])
            if action.get("action") not in {"search_internal","search_web","read_webpage","answer","insufficient"}:
                raise RuntimeError(f"Unsupported retrieval action in {r['id']}")
    return rows

def split_rows(rows):
    rng = random.Random(SEED)
    groups = {}
    for r in rows: groups.setdefault(r["category"], []).append(r)
    train, valid = [], []
    for group in groups.values():
        rng.shuffle(group)
        n_valid = max(2, round(len(group)*0.2))
        valid.extend(group[:n_valid]); train.extend(group[n_valid:])
    rng.shuffle(train); rng.shuffle(valid)
    return train, valid

def encode_rows(rows, tokenizer, seq_len, pad_id, eos_id):
    encoded, audit = [], {"records":len(rows),"truncated":0,"prompt_tokens":0,"completion_tokens_original":0,"completion_tokens_kept":0}
    for row in rows:
        if row["category"] == "retrieval_decision":
            question, evidence = split_retrieval_prompt(row["prompt"])
            prompt = build_controller_prompt(question, evidence, tokenizer, seq_len - 2)
        else:
            prompt = build_answer_prompt(row["prompt"])
        p = tokenizer.encode(prompt).ids
        c = tokenizer.encode(row["completion"]).ids
        audit["prompt_tokens"] += len(p)
        audit["completion_tokens_original"] += len(c)
        if len(p) >= seq_len-2:
            raise RuntimeError(f"Prompt too long for context in {row['id']}: {len(p)} tokens")
        keep = seq_len-len(p)-1
        if len(c)>keep:
            audit["truncated"] += 1
            c = c[:keep]
        audit["completion_tokens_kept"] += len(c)
        ids = p+c+[eos_id]
        labels = [IGNORE]*len(p) + c + [eos_id]
        x, y = ids[:-1], labels[1:]
        # Causal LM logits at position t predict token t+1. Mask until the final
        # prompt token so the first completion token is supervised.
        y = [IGNORE]*(len(p)-1) + c + [eos_id]
        x = ids[:-1]
        pad = seq_len-len(x)
        x += [pad_id]*pad; y += [IGNORE]*pad
        encoded.append((torch.tensor(x,dtype=torch.long),torch.tensor(y,dtype=torch.long)))
    audit["completion_token_retention"] = audit["completion_tokens_kept"]/max(audit["completion_tokens_original"],1)
    return encoded,audit

def evaluate(model, loader, device):
    model.eval(); total=0.0; count=0
    with torch.no_grad():
        for x,y in loader:
            logits=model(x.to(device))
            loss=nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),y.to(device).reshape(-1),ignore_index=IGNORE,reduction="sum")
            total += float(loss.item()); count += int(y.ne(IGNORE).sum())
    mean=total/max(count,1)
    return {"loss_per_completion_token":mean,"perplexity":math.exp(mean) if mean<80 else None,"completion_tokens":count}

def generate(model, tokenizer, prompt, seq_len, eos_id, max_new=100):
    model.eval()
    prefix=tokenizer.encode(prompt).ids
    if not prefix or len(prefix) >= seq_len:
        raise RuntimeError(f"Evaluation prompt must fit within {seq_len - 1} tokens; got {len(prefix)}.")
    out=list(prefix)
    with torch.no_grad():
        for _ in range(max_new):
            x=torch.tensor([out[-seq_len:]],dtype=torch.long)
            logits=model(x)[0,-1]
            if not torch.isfinite(logits).all(): raise RuntimeError("Non-finite generation logits.")
            nxt=int(logits.argmax().item())
            if nxt==eos_id: break
            out.append(nxt)
    return tokenizer.decode(out[len(prefix):]).strip()

def main():
    random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(2)
    print("CELM prompt format: celm-compact-v1; inference parity enabled.", flush=True)
    for p in (DATA,TOKENIZER_PATH,BASE_CHECKPOINT):
        if not p.is_file(): raise RuntimeError(f"Missing required artifact: {p}")
    rows=load_rows(); train_rows,valid_rows=split_rows(rows)
    tokenizer=Tokenizer.from_file(str(TOKENIZER_PATH))
    checkpoint=torch.load(BASE_CHECKPOINT,map_location="cpu",weights_only=True)
    cfg=checkpoint["config"]
    if cfg.get("tokenizer_version")!="celm-byte-bpe-0.3": raise RuntimeError("Base checkpoint is not paired with tokenizer v0.3.")
    if tokenizer.get_vocab_size()!=int(cfg["vocab_size"]): raise RuntimeError("Tokenizer/checkpoint vocabulary mismatch.")
    pad_id=tokenizer.token_to_id("<|pad|>"); eos_id=tokenizer.token_to_id("<|eos|>")
    if pad_id!=int(cfg["pad_token_id"]) or eos_id!=int(cfg["eos_token_id"]): raise RuntimeError("Special token ID mismatch.")
    seq_len=int(cfg["sequence_length"])
    train_data,train_audit=encode_rows(train_rows,tokenizer,seq_len,pad_id,eos_id)
    valid_data,valid_audit=encode_rows(valid_rows,tokenizer,seq_len,pad_id,eos_id)
    model=CELMTinyGPT(int(cfg["vocab_size"]),seq_len,pad_id,int(cfg["width"]),int(cfg["layers"]),int(cfg["heads"]))
    model.load_state_dict(checkpoint["state_dict"],strict=True)
    device=torch.device("cpu"); model.to(device)
    train_loader=DataLoader(Examples(train_data),batch_size=BATCH,shuffle=True,generator=torch.Generator().manual_seed(SEED))
    valid_loader=DataLoader(Examples(valid_data),batch_size=BATCH,shuffle=False)
    probes=[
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
    before=evaluate(model,valid_loader,device)
    # Run identical unseen probes on the untouched base checkpoint before fine-tuning.
    baseline_results=[]
    for p in probes:
        if p["category"] == "retrieval_decision":
            eval_prompt = build_controller_prompt(p["question"], p["evidence"], tokenizer, seq_len - 2)
        else:
            eval_prompt = build_answer_prompt(p["question"])
        generated = generate(model,tokenizer,eval_prompt,seq_len,eos_id)
        item={**p,"generated":generated}
        if "expected_action" in p:
            try:
                obj=json.loads(generated); item["parsed_action"]=obj.get("action"); item["action_match"]=obj.get("action")==p["expected_action"]
            except Exception: item["parsed_action"]=None; item["action_match"]=False
        baseline_results.append(item)
    optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.01)
    history=[]; best=float("inf"); best_state=None
    for epoch in range(1,EPOCHS+1):
        model.train(); total=0.0; steps=0
        for x,y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits=model(x.to(device))
            loss=nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),y.to(device).reshape(-1),ignore_index=IGNORE)
            if not torch.isfinite(loss): raise RuntimeError("Non-finite training loss.")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            total+=float(loss.item()); steps+=1
        val=evaluate(model,valid_loader,device)
        entry={"epoch":epoch,"mean_train_batch_loss":total/max(steps,1),"validation":val,"steps":steps}
        history.append(entry); print(json.dumps(entry),flush=True)
        if val["loss_per_completion_token"]<best:
            best=val["loss_per_completion_token"]
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if best_state is None: raise RuntimeError("No best checkpoint was produced.")
    model.load_state_dict(best_state)
    OUT.mkdir(parents=True,exist_ok=True)
    torch.save({"state_dict":model.state_dict(),"config":cfg,"base_checkpoint":"celm-neural-network.pt",
        "experiment":"isolated experimental learning v1","tokenizer_version":"celm-byte-bpe-0.3"},OUT/"celm-experimental-checkpoint.pt")
    # Independent evaluation prompts are not present in the 52 training records.
    results=[]
    for p in probes:
        if p["category"] == "retrieval_decision":
            eval_prompt = build_controller_prompt(p["question"], p["evidence"], tokenizer, seq_len - 2)
        else:
            eval_prompt = build_answer_prompt(p["question"])
        answer=generate(model,tokenizer,eval_prompt,seq_len,eos_id)
        item={**p,"generated":answer}
        if "expected_action" in p:
            try:
                obj=json.loads(answer); item["parsed_action"]=obj.get("action"); item["action_match"]=obj.get("action")==p["expected_action"]
            except Exception: item["parsed_action"]=None; item["action_match"]=False
        results.append(item)
    action_results=[x for x in results if "expected_action" in x]
    report={
      "experiment":"CELM isolated experimental learning v1","status":"completed",
      "created_at_utc":datetime.now(timezone.utc).isoformat(),"records_total":len(rows),
      "records_by_category":dict(Counter(r["category"] for r in rows)),
      "split":{"training_records":len(train_rows),"validation_records":len(valid_rows),
        "training_ids":[r["id"] for r in train_rows],"validation_ids":[r["id"] for r in valid_rows]},
      "tokenizer":{"version":"celm-byte-bpe-0.3","vocabulary_size":tokenizer.get_vocab_size(),"retrained":False},
      "prompt_format":{"version":"celm-compact-v1","shared_with_inference":True,"context_overflow":"fail_closed"},
      "base_checkpoint":"previous full-corpus CELM checkpoint (not modified)",
      "training":{"epochs":EPOCHS,"learning_rate":LR,"batch_size":BATCH,"sequence_length":seq_len,
        "train_encoding_audit":train_audit,"validation_encoding_audit":valid_audit,
        "validation_before_finetuning":before,"history":history,"best_validation_loss":best},
      "base_checkpoint_unseen_question_evaluation":{"total":len(baseline_results),"results":baseline_results},
      "unseen_question_evaluation":{"total":len(results),"retrieval_action_cases":len(action_results),
        "valid_json_actions":sum(x["parsed_action"] is not None for x in action_results),
        "correct_retrieval_actions":sum(x["action_match"] for x in action_results),"results":results},
      "corpus_integration":"none; experimental records remain separate; no Supabase writes; 101 evaluation records untouched"
    }
    (OUT/"experimental-learning-report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"result":"success","records":len(rows),"training_records":len(train_rows),
      "validation_records":len(valid_rows),"validation_loss_before":before["loss_per_completion_token"],
      "validation_loss_best":best,"valid_json_actions":report["unseen_question_evaluation"]["valid_json_actions"],
      "correct_retrieval_actions":report["unseen_question_evaluation"]["correct_retrieval_actions"],
      "checkpoint":str(OUT/"celm-experimental-checkpoint.pt")},indent=2),flush=True)

if __name__=="__main__":
    from train_celm_neural_network import CELMTinyGPT
    main()
