#!/usr/bin/env python3
"""Supervised pilot fine-tuning for CELM's neural research controller."""
from __future__ import annotations
import json, os, random
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from train_celm_neural_network import CELMTinyGPT

BASE=Path("model-artifact/celm-neural-network.pt")
TOKENIZER=Path("tokenizer-artifact/celm-tokenizer.json")
OUT=Path("controller-output")
SEED=20261215
EPOCHS=int(os.getenv("CELM_CONTROLLER_EPOCHS","5"))
BATCH=int(os.getenv("CELM_CONTROLLER_BATCH_SIZE","16"))
LR=float(os.getenv("CELM_CONTROLLER_LR","0.00003"))
IGNORE=-100

QUESTIONS=[
"Explain photosynthesis.","Why do plants need sunlight?","How does evaporation work?",
"Explain the water cycle.","What causes day and night?","How do vaccines work?",
"Compare Uganda and Kenya population estimates.","What is the current USD to UGX exchange rate?",
"Who won the latest national election?","What are the current visa rules for Uganda?",
"How do I calculate the area of a rectangle?","Explain the difference between weather and climate.",
"What changed in the latest Python release?","What is the capital of Uganda?",
"How does a solar panel work?","Compare two treatments using current clinical guidance.",
"What are the current school term dates?","Explain why metals conduct electricity.",
"What is the latest inflation rate?","How can I safely reset a forgotten account password?"
]
EVIDENCE=[
"Plants use light energy to convert carbon dioxide and water into sugars and oxygen. Chlorophyll absorbs light.",
"Evaporation changes liquid water into water vapour when molecules gain enough energy.",
"Earth rotates on its axis, causing the cycle of day and night.",
"The water cycle includes evaporation, condensation, precipitation and collection.",
"A rectangle's area is its length multiplied by its width.",
"A solar panel converts light energy into electrical energy using photovoltaic cells.",
"Uganda estimate: older general overview only; no reference year or official source.",
"One undated paragraph gives a figure but no source, date or methodology.",
"Two sources provide different figures and refer to different years.",
"A general article explains the topic but does not answer the requested comparison.",
"A current value is requested, but the retrieved corpus contains no current data.",
"A general record defines the concept but omits requested details."
]
SNIPPETS=[
"Official statistics agency page with latest estimate, date and methodology.",
"Government ministry page updated this year describing current regulation.",
"Official release notes identify current software version and changes.",
"Central bank publication gives the exchange rate and publication date.",
"Two independent authoritative sources report the same figure and period."
]
URLS=["https://example.org/official-statistics","https://example.org/government-guidance","https://example.org/official-release"]

def make_cases():
    cases=[]
    for q in QUESTIONS:
        cases.append((f"Q:{q[:95]}\nE:none\nNEXT:",{"action":"search_internal","queries":[q]}))
    for i,q in enumerate(QUESTIONS):
        ev=EVIDENCE[6+i%6]
        cases.append((f"Q:{q[:90]}\nE:internal partial: {ev[:120]}\nNEXT:",{"action":"search_web","query":q}))
    for i,q in enumerate(QUESTIONS):
        url=URLS[i%len(URLS)]; snippet=SNIPPETS[i%len(SNIPPETS)]
        cases.append((f"Q:{q[:85]}\nE:web result: {snippet[:100]} URL:{url}\nNEXT:",{"action":"read_webpage","urls":[url]}))
    stable=[
("Why do plants need sunlight?",EVIDENCE[0]),("How does evaporation work?",EVIDENCE[1]),
("What causes day and night?",EVIDENCE[2]),("What is the water cycle?",EVIDENCE[3]),
("How do I calculate rectangle area?",EVIDENCE[4]),("How does a solar panel work?",EVIDENCE[5]),
("Explain photosynthesis.",EVIDENCE[0]),("Explain evaporation.",EVIDENCE[1])]
    for q,ev in stable:
        for _ in range(12):
            cases.append((f"Q:{q}\nE1:{ev[:135]}\nE2:Independent reference confirms the same mechanism.\nNEXT:",
              {"action":"answer","answer":"The evidence explains the requested concept and its main mechanism.","citation_ids":["E1","E2"]}))
    for i,q in enumerate(QUESTIONS):
        ev=EVIDENCE[6+i%6]
        cases.append((f"Q:{q[:90]}\nE:conflicting or undated: {ev[:115]}\nNEXT:",
          {"action":"insufficient","reason":"Evidence is incomplete, undated or conflicting; reliable evidence is required."}))
    random.Random(SEED).shuffle(cases)
    return cases

class SFTDataset(Dataset):
    def __init__(self,cases,tok,seq_len,eos,pad):
        self.rows=[]
        for prompt,action in cases:
            p=tok.encode(prompt).ids
            target=tok.encode(json.dumps(action,separators=(",",":"),ensure_ascii=False)).ids+[eos]
            if len(target)>=seq_len: target=target[:seq_len-1]+[eos]
            p=p[-max(8,seq_len-len(target)):]
            target=target[:seq_len-len(p)]
            ids=p+target; labels=[IGNORE]*len(p)+target
            n=seq_len-len(ids); ids += [pad]*n; labels += [IGNORE]*n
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
    random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(2)
    if not BASE.is_file() or not TOKENIZER.is_file(): raise RuntimeError("Base checkpoint or tokenizer missing.")
    tok=Tokenizer.from_file(str(TOKENIZER))
    ckpt=torch.load(BASE,map_location="cpu",weights_only=True); cfg=ckpt["config"]
    if cfg.get("tokenizer_version")!="celm-byte-bpe-0.2": raise RuntimeError("Tokenizer mismatch.")
    model=CELMTinyGPT(int(cfg["vocab_size"]),int(cfg["sequence_length"]),int(cfg["pad_token_id"]),int(cfg["width"]),int(cfg["layers"]),int(cfg["heads"]))
    model.load_state_dict(ckpt["state_dict"]); model.train()
    cases=make_cases(); rng=random.Random(SEED); rng.shuffle(cases)
    split=max(1,int(len(cases)*0.9)); train_cases=cases[:split]; val_cases=cases[split:]
    seq=int(cfg["sequence_length"]); eos=int(cfg["eos_token_id"]); pad=int(cfg["pad_token_id"])
    train_dl=DataLoader(SFTDataset(train_cases,tok,seq,eos,pad),batch_size=BATCH,shuffle=True)
    val_dl=DataLoader(SFTDataset(val_cases,tok,seq,eos,pad),batch_size=BATCH)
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
        history.append({"epoch":epoch,"mean_train_loss":total/max(steps,1),"validation":val})
        print(json.dumps(history[-1]),flush=True)
    OUT.mkdir(exist_ok=True); target=OUT/"celm-research-controller-v1.pt"
    torch.save({"state_dict":model.state_dict(),"config":cfg,"training_mode":"supervised_controller_finetuning","base_checkpoint_run":"49544144794","tokenizer_run":"49538021240"},target)
    report={"experiment":"CELM Research Controller SFT v1","status":"completed","seed":SEED,"synthetic_supervised_examples":len(cases),"train_examples":len(train_cases),"validation_examples":len(val_cases),"sequence_length":seq,"epochs":EPOCHS,"batch_size":BATCH,"learning_rate":LR,"initial_validation":initial,"history":history,"source_data_note":"Deterministic labelled pilot scenarios. Supabase retrieval-control records were not incorporated because their content/schema could not be inspected during this run.","supabase_data_modified":False,"checkpoint":target.name}
    (OUT/"controller-training-report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"result":"success","checkpoint":str(target),"examples":len(cases),"final_validation":history[-1]["validation"]},indent=2),flush=True)
if __name__=="__main__": main()
