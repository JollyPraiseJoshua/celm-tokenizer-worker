#!/usr/bin/env python3
"""Read-only diagnostic of CELM QA checkpoints: teacher-forced prediction by answer position and free generation."""
from __future__ import annotations
import json, math, random
from pathlib import Path
import torch
from torch import nn
from tokenizers import Tokenizer
from train_celm_neural_network import CELMTinyGPT
from celm_prompt_format import build_answer_prompt

DATA = Path("experimental-learning-v2a/validation.jsonl")
TOKENIZER = Path("tokenizer-artifact/celm-tokenizer.json")
BASE = Path("neural-network-artifact/celm-neural-network.pt")
EPOCHS = Path("epoch-artifact")
OUT = Path("qa-generation-diagnostic")
IGNORE = -100
SEED = 20261217

def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

def load_model(path, tokenizer):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    c = ck["config"]
    if c.get("tokenizer_version") != "celm-byte-bpe-0.3" or tokenizer.get_vocab_size() != int(c["vocab_size"]):
        raise RuntimeError(f"Tokenizer/checkpoint mismatch: {path}")
    pad = tokenizer.token_to_id("<|pad|>"); eos = tokenizer.token_to_id("<|eos|>")
    if pad != int(c["pad_token_id"]) or eos != int(c["eos_token_id"]):
        raise RuntimeError(f"Special token mismatch: {path}")
    m = CELMTinyGPT(int(c["vocab_size"]), int(c["sequence_length"]), pad, int(c["width"]), int(c["layers"]), int(c["heads"]))
    m.load_state_dict(ck["state_dict"], strict=True); m.eval()
    return m, c, eos

def teacher_forced(model, tokenizer, records, cfg, eos):
    seq = int(cfg["sequence_length"]); pad = int(cfg["pad_token_id"])
    buckets = {k: {"n":0,"loss":0.0,"top1":0,"rank_sum":0.0} for k in ("1","2","3","4-8","9+")}
    total_loss=0.0; total_n=0
    with torch.no_grad():
        for r in records:
            p = tokenizer.encode(build_answer_prompt(r["prompt"])).ids
            a = tokenizer.encode(r["completion"]).ids + [eos]
            if len(p)+len(a)>seq: raise RuntimeError("Validation answer would truncate.")
            full=p+a
            x=full[:-1]
            x += [pad]*(seq-len(x))
            logits=model(torch.tensor([x],dtype=torch.long))[0]
            for j,target in enumerate(a):
                pos = len(p)-1+j
                vec=logits[pos]
                loss=float(nn.functional.cross_entropy(vec.view(1,-1),torch.tensor([target])).item())
                rank=1+int((vec>vec[target]).sum().item())
                key=str(j+1) if j<3 else ("4-8" if j<8 else "9+")
                b=buckets[key]; b["n"]+=1; b["loss"]+=loss; b["top1"]+=int(int(vec.argmax())==target); b["rank_sum"]+=rank
                total_loss+=loss; total_n+=1
    for b in buckets.values():
        n=b["n"]
        if n: b.update(mean_loss=b["loss"]/n,top1_accuracy=b["top1"]/n,mean_target_rank=b["rank_sum"]/n)
        b.pop("loss"); b.pop("top1"); b.pop("rank_sum")
    return {"completion_token_count":total_n,"mean_loss":total_loss/max(total_n,1),"positions":buckets}

def generate(model, tokenizer, question, cfg, eos, mode):
    seq=int(cfg["sequence_length"]); prefix=tokenizer.encode(build_answer_prompt(question)).ids
    out=list(prefix); rng=torch.Generator().manual_seed(SEED+len(question))
    with torch.no_grad():
        for _ in range(min(80,seq-len(prefix))):
            logits=model(torch.tensor([out[-seq:]],dtype=torch.long))[0,-1]
            if mode=="greedy":
                nxt=int(logits.argmax())
            else:
                values,indices=torch.topk(logits, k=min(20,logits.numel()))
                probs=torch.softmax(values/0.8,dim=-1)
                pick=int(torch.multinomial(probs,1,generator=rng))
                nxt=int(indices[pick])
            if nxt==eos: break
            out.append(nxt)
    continuation=out[len(prefix):]
    return {"text":tokenizer.decode(continuation).strip(),"generated_tokens":len(continuation),"ended_with_eos":len(continuation)<min(80,seq-len(prefix))}

def main():
    for p in (DATA,TOKENIZER,BASE):
        if not p.is_file(): raise RuntimeError(f"Missing {p}")
    tok=Tokenizer.from_file(str(TOKENIZER)); validation=rows(DATA)
    probes=[
      "Why does a metal spoon feel colder than a wooden spoon in the same room?",
      "What is the difference between correlation and causation?",
      "Explain recursion to a beginner using one simple analogy.",
      "Give exactly two reasons software needs documentation.",
      "How does evaporation contribute to the water cycle?",
      "Why do plants need sunlight?",
      "What is the purpose of a computer operating system?",
      "How can regular exercise benefit the human body?",
      "Why is clean drinking water important to communities?",
      "Explain the difference between weather and climate."
    ]
    paths={"base":BASE,"epoch_1":EPOCHS/"celm-qa-only-epoch-1.pt","epoch_3":EPOCHS/"celm-qa-only-epoch-3.pt","epoch_5":EPOCHS/"celm-qa-only-epoch-5.pt"}
    report={"experiment":"CELM QA checkpoint generation diagnostic v2-A","read_only":True,"validation_records":len(validation),"reserved_101_evaluation_records_read":False,"tokenizer_retrained":False,"checkpoints":{}}
    for name,path in paths.items():
        if not path.is_file(): raise RuntimeError(f"Missing checkpoint {path}")
        model,cfg,eos=load_model(path,tok)
        report["checkpoints"][name]={
          "teacher_forced_validation":teacher_forced(model,tok,validation,cfg,eos),
          "free_generation":[{"question":q,"greedy":generate(model,tok,q,cfg,eos,"greedy"),"top_k_sampling":generate(model,tok,q,cfg,eos,"sample")} for q in probes]
        }
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"qa-generation-diagnostic-v2a.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"result":"success","checkpoints":list(report["checkpoints"]),"validation_records":len(validation),"output":"qa-generation-diagnostic-v2a.json"},indent=2),flush=True)

if __name__=="__main__":
    torch.set_num_threads(2)
    main()
