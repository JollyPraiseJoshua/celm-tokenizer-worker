#!/usr/bin/env python3
"""Train an isolated CELM retrieval controller from verified approved control records."""
from __future__ import annotations
import hashlib
import json
import os
import random
import re
import unicodedata
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from collections import Counter
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"experiments"))
from train_celm_neural_network import CELMTinyGPT

DATASET_ID="2c970cf3-90cd-4f42-90c5-ee4800e4db12"
BASE=Path("model-artifact/celm-neural-network.pt")
TOKENIZER=Path("tokenizer-artifact/celm-tokenizer.json")
OUT=Path("controller-v2-output")
SEED=20261222
EPOCHS=int(os.getenv("CELM_CONTROLLER_EPOCHS","8"))
BATCH=int(os.getenv("CELM_CONTROLLER_BATCH_SIZE","8"))
LR=float(os.getenv("CELM_CONTROLLER_LR","0.00002"))
IGNORE=-100
EXPECTED_TOKENIZER_VERSION="celm-byte-bpe-0.3"
EXPECTED_TOKENIZER_SHA256="580e2a8b97841922c546978ce81b73e3a02ac35ee7b543234371f6daf5438e09"

def need(k):
    v=os.getenv(k,"").strip()
    if not v: raise RuntimeError("Missing "+k)
    return v

def fetch_approved_decisions(base, key):
    params={
      "select":"id,dataset_id,text_content,review_status,quality_status,content_type",
      "dataset_id":f"eq.{DATASET_ID}",
      "review_status":"eq.approved",
      "quality_status":"eq.passed",
      "text_content":"like.*Assistant: Retrieval-control decision:*",
      "order":"id.asc",
      "limit":"1000",
    }
    url=base.rstrip("/")+"/rest/v1/training_examples?"+urlencode(params,safe="*:")
    req=Request(url,headers={"apikey":key,"Authorization":f"Bearer {key}",
      "Accept-Profile":"celm","Accept":"application/json"})
    with urlopen(req,timeout=45) as response:
      data=json.loads(response.read().decode("utf-8"))
    if not isinstance(data,list):
      raise RuntimeError("Supabase REST returned a non-list dataset response.")
    return data

def norm(s):
    return unicodedata.normalize("NFC",re.sub(r"[ \t\n\r\f\v]+"," ",s.strip()))

def label_for(decision):
    s=decision.lower()
    if "stable, general-knowledge explanation request" in s or "retrieval is unnecessary" in s:
        return "answer"
    if "search the internal corpus first" in s or "break the task into linked subquestions" in s or "use internal records for stable context" in s:
        return "search_internal"
    if any(phrase in s for phrase in ("read the official page", "open the source page", "read the webpage", "open and read", "read the source")):
        return "read_webpage"
    if "ask one concise clarification" in s or "extract the exact entity, jurisdiction, date range, version" in s:
        return "insufficient"
    if "do not guess" in s or "do not manufacture confidence" in s:
        return "insufficient"
    if "stop when evidence is sufficiently" in s or "stop when evidence is sufficient" in s or "attach each citation" in s or "use only portions that directly bear" in s:
        return "answer"
    return "search_web"

def make_target(action, question, decision):
    rationale=decision.strip()[:220]
    if action=="search_internal":
        return {"action":action,"queries":[question[:160]],"reason":rationale}
    if action=="search_web":
        return {"action":action,"query":question[:180],"reason":rationale}
    if action=="read_webpage":
        urls=re.findall(r"https?://[^\\s)\\]}>]+", decision)
        if not urls:
            # A URL must be present in the reviewed decision; never invent one.
            return {"action":"insufficient","reason":"The reviewed decision requests webpage reading but contains no URL."}
        return {"action":"read_webpage","urls":urls[:3],"reason":rationale}
    if action=="insufficient":
        return {"action":action,"reason":rationale}
    return {"action":"answer","reason":rationale}

def extract_cases(rows):
    cases=[]; category=Counter(); seen=set()
    for row in rows:
        text=row.get("text_content")
        if not isinstance(text,str) or not text.strip():
            raise RuntimeError("An approved retrieval-control row has empty text: "+str(row.get("id")))
        digest=hashlib.sha256(norm(text).encode()).hexdigest()
        if digest in seen: raise RuntimeError("Duplicate retrieval-control example: "+str(row.get("id")))
        seen.add(digest)
        users=re.findall(r"(?:^|\n)User:\s*(.*?)(?=\nUser:|\nAssistant:)",text,re.S)
        m=re.search(r"Assistant: Retrieval-control decision:\s*(.*?)(?=\nAssistant:)",text,re.S)
        if len(users)<2 or not m:
            continue
        scenario=norm(users[0]); question=norm(users[1]); decision=norm(m.group(1))
        if not scenario or not question or not decision: continue
        action=label_for(decision)
        prompt=f"CELM|Q:{question[:220]}|E:scenario: {scenario[:420]}|JSON:"
        target=make_target(action,question,decision)
        cases.append((prompt,target,decision))
        category[action]+=1
    if len(cases)!=500:
        raise RuntimeError(f"Expected exactly 500 approved decision examples after parsing; got {len(cases)}. Refusing partial/ambiguous training.")
    if sum(category.values())!=500:
        raise RuntimeError("Action-label accounting mismatch.")
    return cases,dict(category)

class SFT(Dataset):
    def __init__(self,cases,tok,seq,eos,pad):
        self.rows=[]
        for prompt,target,_ in cases:
            p=tok.encode(prompt).ids
            y=tok.encode(json.dumps(target,separators=(",",":"),ensure_ascii=False)).ids+[eos]
            if len(y)>=seq: raise RuntimeError("A structured target exceeds the model sequence length.")
            p=p[-(seq-len(y)):]
            ids=p+y
            labels=[IGNORE]*len(p)+y
            n=seq-len(ids)
            ids += [pad]*n
            labels += [IGNORE]*n
            self.rows.append((torch.tensor(ids,dtype=torch.long),torch.tensor(labels,dtype=torch.long)))
    def __len__(self): return len(self.rows)
    def __getitem__(self,i): return self.rows[i]

def evaluate(model,loader):
    model.eval(); total=0.; count=0
    with torch.no_grad():
        for x,y in loader:
            logits=model(x)
            loss=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=IGNORE,reduction="sum")
            total+=float(loss); count+=int(y.ne(IGNORE).sum())
    return {"target_token_loss":total/max(count,1),"target_tokens":count}

def main():
    if not BASE.is_file() or not TOKENIZER.is_file(): raise RuntimeError("Base checkpoint or matching tokenizer is missing.")
    torch.set_num_threads(2); random.seed(SEED); torch.manual_seed(SEED)
    tokenizer_bytes=TOKENIZER.read_bytes()
    tokenizer_sha256=hashlib.sha256(tokenizer_bytes).hexdigest()
    if tokenizer_sha256 != EXPECTED_TOKENIZER_SHA256:
        raise RuntimeError(f"Tokenizer SHA-256 mismatch: {tokenizer_sha256}")
    tok=Tokenizer.from_file(str(TOKENIZER))
    ck=torch.load(BASE,map_location="cpu",weights_only=True); cfg=ck["config"]
    if cfg.get("tokenizer_version") != EXPECTED_TOKENIZER_VERSION:
        raise RuntimeError(f"Base checkpoint expects {cfg.get('tokenizer_version')!r}, not {EXPECTED_TOKENIZER_VERSION!r}.")
    if cfg.get("tokenizer_sha256") != EXPECTED_TOKENIZER_SHA256:
        raise RuntimeError("Base checkpoint does not identify the approved v0.3 tokenizer SHA-256.")
    if tok.token_to_id("<|pad|>") != int(cfg["pad_token_id"]) or tok.token_to_id("<|eos|>") != int(cfg["eos_token_id"]):
        raise RuntimeError("Tokenizer special-token IDs do not match the base checkpoint.")
    if tok.get_vocab_size()!=int(cfg["vocab_size"]): raise RuntimeError("Tokenizer vocabulary does not match base checkpoint.")
    rows=fetch_approved_decisions(need("SUPABASE_URL"),need("SUPABASE_SERVICE_ROLE_KEY"))
    if len(rows)!=500: raise RuntimeError(f"Expected 500 approved decision records, found {len(rows)}.")
    if any(r.get("dataset_id")!=DATASET_ID or r.get("review_status")!="approved" or r.get("quality_status")!="passed" for r in rows):
        raise RuntimeError("Dataset approval/quality verification failed.")
    cases,action_counts=extract_cases(rows)
    rng=random.Random(SEED); rng.shuffle(cases)
    split=int(len(cases)*0.85); train_cases=cases[:split]; val_cases=cases[split:]
    seq=int(cfg["sequence_length"]); eos=int(cfg["eos_token_id"]); pad=int(cfg["pad_token_id"])
    train_dl=DataLoader(SFT(train_cases,tok,seq,eos,pad),batch_size=BATCH,shuffle=True,generator=torch.Generator().manual_seed(SEED))
    val_dl=DataLoader(SFT(val_cases,tok,seq,eos,pad),batch_size=BATCH,shuffle=False)
    model=CELMTinyGPT(int(cfg["vocab_size"]),seq,pad,int(cfg["width"]),int(cfg["layers"]),int(cfg["heads"]))
    model.load_state_dict(ck["state_dict"],strict=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.01)
    initial=evaluate(model,val_dl); history=[]
    for epoch in range(1,EPOCHS+1):
        model.train(); total=0.; steps=0
        for x,y in train_dl:
            optimizer.zero_grad(set_to_none=True); logits=model(x)
            loss=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=IGNORE)
            if not torch.isfinite(loss): raise RuntimeError("Non-finite controller loss.")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            total+=float(loss); steps+=1
        val=evaluate(model,val_dl)
        row={"epoch":epoch,"mean_train_loss":total/max(steps,1),"validation":val}
        history.append(row); print(json.dumps(row),flush=True)
    OUT.mkdir(exist_ok=True)
    checkpoint=OUT/"celm-research-controller-v2.pt"
    torch.save({"state_dict":model.state_dict(),"config":cfg,"training_mode":"retrieval_control_sft_v2",
      "base_checkpoint_run":"51879212103","tokenizer_run":"51797432376","source_dataset_id":DATASET_ID},checkpoint)
    report={"experiment":"CELM retrieval controller SFT v2","status":"completed","source_dataset_id":DATASET_ID,
      "approved_quality_passed_records_fetched":len(rows),"parsed_decision_examples":len(cases),
      "excluded_prose_only_records_from_15000_dataset":14500,"action_label_counts":action_counts,
      "train_examples":len(train_cases),"validation_examples":len(val_cases),"epochs":EPOCHS,
      "batch_size":BATCH,"learning_rate":LR,"initial_validation":initial,"history":history,
      "held_out_evaluation_dataset_queried":False,"held_out_evaluation_records_used":0,
      "production_checkpoint_modified":False,"supabase_modified":False,"checkpoint":checkpoint.name,
      "tokenizer_version":EXPECTED_TOKENIZER_VERSION,"tokenizer_sha256":EXPECTED_TOKENIZER_SHA256,
      "limitations":["The 14500 policy-prose records were not treated as executable action labels.",
        "The 500 structured decision records were mapped to supported controller actions by a documented training-time label mapping.",
        "This is a small controller pilot; passing token loss does not establish retrieval competence.",
        "The current gateway has no image retrieval action."]}
    (OUT/"controller-v2-training-report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({"result":"success","checkpoint":checkpoint.name,"action_label_counts":action_counts,
      "final_validation":history[-1]["validation"]},indent=2),flush=True)
if __name__=="__main__": main()
