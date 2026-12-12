#!/usr/bin/env python3
"""Supervised fine-tuning for CELM's own SEARCH/ANSWER retrieval decisions.

Uses synthetic, programmatically generated control examples only. It does not
read or modify Supabase records and never accesses the protected final test set.
"""
from __future__ import annotations
import json, math, os, random, re, sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer

from experiments.train_answer_only_v3 import TinyGPT, EOS_ID

SEED = 20261212
PAD_ID = 1
IGNORE_ID = -100
SEQ_LEN = 256
EPOCHS = int(os.getenv("CELM_CONTROL_EPOCHS", "12"))
BATCH_SIZE = 8
LEARNING_RATE = 2e-5
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("CELM_CONTROL_OUTPUT_DIR", str(ROOT / "retrieval-control-output")))

# Keep this compact prompt identical to the inference-time control prompt.
def build_control_prompt(question: str, evidence: list[str]) -> str:
    evidence_text = "\n".join(f"[{i+1}] {x[:220]}" for i, x in enumerate(evidence))
    if not evidence_text:
        evidence_text = "No evidence retrieved yet."
    return (
        "You decide the next retrieval action for a question.\n"
        "Return exactly one line: SEARCH: focused query OR ANSWER: evidence is sufficient.\n"
        "Search if evidence is absent, incomplete, or does not support the answer. "
        "Answer only when the evidence directly supports the requested information. "
        "Do not invent facts. The search query must target the missing information.\n"
        f"Question: {question}\nEvidence:\n{evidence_text}\nNext action:"
    )

TOPICS = [
("photosynthesis","how plants use light, water and carbon dioxide to make glucose and release oxygen","plant photosynthesis inputs sunlight water carbon dioxide glucose oxygen"),
("water cycle","evaporation, condensation and precipitation move water through the environment","water cycle evaporation condensation precipitation"),
("soil erosion","plant roots hold soil, ground cover reduces runoff, and contour barriers slow water","methods reduce soil erosion on sloping farmland"),
("encryption","encryption transforms readable data using a key so authorized users can recover it","encryption plaintext ciphertext key decryption"),
("hashing","hashing maps data to a fixed-length digest and is designed not to be reversed","cryptographic hash fixed length digest one way"),
("binary search","binary search repeatedly halves a sorted search interval","binary search requires sorted list halves interval"),
("supply demand","when demand rises while supply is fixed, buyers compete and equilibrium price can rise","demand increase fixed supply equilibrium price"),
("heat transfer","metal conducts heat faster than wood, so it draws heat from skin more quickly","thermal conductivity metal wood heat transfer"),
("antibiotics","antibiotics act against bacteria and do not treat viral infections","antibiotics bacteria not viruses"),
("vaccination","vaccines train immune responses to recognize a pathogen or parts of it","vaccines immune system pathogen immune memory"),
("gravity","massive bodies attract one another; near Earth gravity accelerates falling objects","gravity attraction masses acceleration near Earth"),
("electric circuits","current flows in a complete conducting path when a potential difference drives it","electric circuit closed path current voltage"),
("fractions","equivalent fractions represent the same value using proportionally scaled numerator and denominator","equivalent fractions numerator denominator same value"),
("climate","climate describes long-term patterns while weather describes short-term atmospheric conditions","difference weather short term climate long term"),
("database indexing","an index helps a database locate rows without scanning every row","database index locate rows query performance"),
("password security","long unique passwords and multi-factor authentication reduce account compromise risk","strong unique passwords multi factor authentication"),
("evaporation","greater exposed surface area can increase evaporation rate under comparable conditions","surface area effect evaporation rate"),
("ecosystems","producers capture energy, consumers eat organisms, and decomposers recycle nutrients","ecosystem producers consumers decomposers nutrients"),
("democracy","citizens participate in choosing representatives and influencing public decisions","democracy citizens elections representation"),
("inflation","a sustained general rise in prices reduces the purchasing power of money","inflation general price level purchasing power"),
("osmosis","water moves across a selectively permeable membrane toward higher solute concentration","osmosis water selectively permeable membrane solute"),
("volcanoes","magma reaching the surface is called lava and eruptions release gases and material","volcanic eruption magma lava gases"),
("renewable energy","solar, wind and hydropower are replenished naturally on human timescales","renewable energy solar wind hydropower"),
("machine learning","models learn statistical patterns from examples to make predictions or decisions","machine learning model training examples patterns"),
("HTTP","HTTP is an application protocol used for communication between web clients and servers","HTTP web client server request response"),
("photosynthesis location","photosynthesis mainly occurs in chloroplasts containing chlorophyll","chloroplast chlorophyll location photosynthesis"),
("water boiling","at standard atmospheric pressure pure water boils at about 100 degrees Celsius","water boiling point standard atmospheric pressure 100 C"),
("human digestion","digestion breaks food into smaller molecules that can be absorbed","digestive system breakdown food nutrient absorption"),
("tectonic plates","plate movement causes earthquakes, volcanoes and mountain building","tectonic plate movement earthquakes volcanoes mountains"),
("fraud prevention","verify identity, protect credentials, and independently confirm unusual payment requests","prevent online payment fraud verify identity credentials"),
("software testing","tests compare actual behavior with expected behavior to detect defects","software testing actual expected behavior defects"),
("photosynthesis equation","carbon dioxide and water plus light produce glucose and oxygen","photosynthesis chemical equation carbon dioxide water glucose oxygen"),
("safe drinking water","filtration and disinfection can remove particles and inactivate harmful microbes","drinking water treatment filtration disinfection"),
("weather forecasting","forecasts use observations and atmospheric models to estimate future conditions","weather forecast observations atmospheric models"),
("market competition","competition can pressure firms to improve quality, efficiency and prices","market competition firms quality efficiency prices"),
("computer memory","RAM temporarily stores data and instructions actively used by a computer","RAM temporary working memory computer"),
("sound","sound is a mechanical wave that requires a medium to travel","sound mechanical wave medium propagation"),
("magnetism","moving electric charges and magnetic materials are associated with magnetic fields","magnetic field moving charges magnetic materials"),
("fractions division","dividing by a nonzero fraction is equivalent to multiplying by its reciprocal","divide fractions reciprocal multiplication"),
("water conservation","repairing leaks, efficient irrigation and reducing waste conserve water","practical water conservation methods"),
]

def build_examples():
    rng = random.Random(SEED)
    examples=[]
    for topic, fact, query in TOPICS:
        question_forms=[
            f"Explain {topic} and how it works.",
            f"What should I know about {topic}?",
            f"How does {topic} work, and why is it important?",
        ]
        for q in question_forms:
            # No evidence: model must decide to search for the needed topic facts.
            examples.append((q, [], f"SEARCH: {query}"))
            # Partial evidence: model must seek the missing detail, not answer prematurely.
            partial=f"Some background information about {topic} is available, but it does not explain {fact.split(',')[0]}."
            missing_query=f"{query} detailed explanation missing information"
            examples.append((q, [partial], f"SEARCH: {missing_query}"))
            # Sufficient evidence: model may stop searching.
            sufficient=f"Relevant evidence: {fact.capitalize()}."
            examples.append((q, [sufficient], "ANSWER: evidence is sufficient"))
    rng.shuffle(examples)
    # Hold out examples from model fitting for a simple control-behavior validation.
    split=max(1,int(len(examples)*0.10))
    return examples[split:], examples[:split]

class ControlDataset(Dataset):
    def __init__(self, tokenizer, examples):
        self.rows=[]
        for question,evidence,target in examples:
            prompt_ids=tokenizer.encode(build_control_prompt(question,evidence)).ids
            target_ids=tokenizer.encode(" "+target).ids+[EOS_ID]
            # Keep the prompt tail so the action instruction and current evidence remain visible.
            if len(prompt_ids)>=SEQ_LEN-2:
                prompt_ids=prompt_ids[-(SEQ_LEN-len(target_ids)-1):]
            room=SEQ_LEN-len(prompt_ids)
            target_ids=target_ids[:max(1,room)]
            ids=prompt_ids+target_ids
            labels=[IGNORE_ID]*max(0,len(prompt_ids)-1)+ids[len(prompt_ids):]
            x=ids[:-1]
            y=labels[:len(x)]
            pad=SEQ_LEN-len(x)
            if pad>0:
                x += [PAD_ID]*pad
                y += [IGNORE_ID]*pad
            if len(x)==SEQ_LEN and any(t!=IGNORE_ID for t in y):
                self.rows.append((torch.tensor(x),torch.tensor(y)))
        if not self.rows:
            raise RuntimeError("No usable retrieval-control training examples.")
    def __len__(self): return len(self.rows)
    def __getitem__(self,i): return self.rows[i]

def loss_for(model, loader):
    model.eval(); total=0.0; count=0
    with torch.no_grad():
        for x,y in loader:
            logits=model(x)
            loss=nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),
                ignore_index=IGNORE_ID,reduction="sum")
            total+=float(loss.item()); count+=int(y.ne(IGNORE_ID).sum())
    if not count: raise RuntimeError("No validation action tokens.")
    return total/count

def generate(model, tokenizer, prompt, limit=40):
    ids=tokenizer.encode(prompt).ids[-SEQ_LEN:]
    generated=list(ids)
    with torch.no_grad():
        for _ in range(limit):
            x=torch.tensor([generated[-SEQ_LEN:]],dtype=torch.long)
            logits=model(x)[0,-1]
            if not torch.isfinite(logits).all(): raise RuntimeError("Non-finite model logits.")
            token=int(logits.argmax().item())
            if token==EOS_ID: break
            generated.append(token)
    return tokenizer.decode(generated[len(ids):]).strip()

def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    tokenizer_path=Path(os.getenv("CELM_TOKENIZER_PATH","combined-learning-output/celm-tokenizer.json"))
    checkpoint_path=Path(os.getenv("CELM_BASE_CHECKPOINT","combined-learning-output/celm-combined-best.pt"))
    if not tokenizer_path.is_file() or not checkpoint_path.is_file():
        raise RuntimeError("Combined checkpoint or persisted tokenizer is missing.")
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
    config=checkpoint["config"]
    if config.get("architecture")!="TinyGPT" or config.get("vocab_size")!=tokenizer.get_vocab_size():
        raise RuntimeError("Base checkpoint and tokenizer do not match.")
    model=TinyGPT(vocab_size=config["vocab_size"],seq_len=config["sequence_length"],
        width=config["width"],layers=config["layers"],heads=config["heads"])
    model.load_state_dict(checkpoint["state_dict"],strict=True)
    train_examples,valid_examples=build_examples()
    train_data=ControlDataset(tokenizer,train_examples)
    valid_data=ControlDataset(tokenizer,valid_examples)
    train_loader=DataLoader(train_data,batch_size=BATCH_SIZE,shuffle=True)
    valid_loader=DataLoader(valid_data,batch_size=BATCH_SIZE)
    initial=loss_for(model,valid_loader)
    optimizer=torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE,weight_decay=0.01)
    history=[]; best=float("inf"); best_state=None
    for epoch in range(1,EPOCHS+1):
        model.train(); total=0.0; steps=0
        for x,y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits=model(x)
            loss=nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=IGNORE_ID)
            if not torch.isfinite(loss): raise RuntimeError("Non-finite control training loss.")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            total+=float(loss.item()); steps+=1
        val=loss_for(model,valid_loader)
        history.append({"epoch":epoch,"mean_train_batch_loss":total/max(steps,1),"validation_loss_per_action_token":val})
        print(json.dumps(history[-1]),flush=True)
        if val<best:
            best=val
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if best_state is None: raise RuntimeError("No best retrieval controller checkpoint.")
    model.load_state_dict(best_state)
    # Validate real generated actions on held-out synthetic prompts, not only loss.
    generated=[]
    for question,evidence,target in valid_examples:
        raw=generate(model,tokenizer,build_control_prompt(question,evidence))
        match=re.match(r"^(SEARCH|ANSWER)\s*:\s*(.*)$",raw,re.I|re.S)
        predicted=(match.group(1).upper()+": "+match.group(2).strip()) if match else "INVALID"
        generated.append({"question":question,"expected_action":target.split(":",1)[0],
            "expected_output":target,"model_output":raw,"predicted_action":predicted.split(":",1)[0]})
    valid_count=sum(x["predicted_action"] in ("SEARCH","ANSWER") for x in generated)
    action_accuracy=sum(x["predicted_action"]==x["expected_action"] for x in generated)/max(1,len(generated))
    torch.save({"state_dict":model.state_dict(),"config":config,
        "control_finetuning":{"seed":SEED,"epochs":EPOCHS,"learning_rate":LEARNING_RATE,
        "training_examples":len(train_data),"validation_examples":len(valid_data)}},
        OUT/"celm-retrieval-controller.pt")
    report={
        "experiment":"CELM supervised retrieval-control fine-tuning",
        "created_at_utc":datetime.now(timezone.utc).isoformat(),
        "training_data":"Synthetic control examples only; no Supabase corpus rows read or changed.",
        "training_examples":len(train_data),"validation_examples":len(valid_data),
        "topics":len(TOPICS),"initial_validation_loss":initial,"best_validation_loss":best,
        "epochs":EPOCHS,"learning_rate":LEARNING_RATE,"history":history,
        "held_out_generation_diagnostics":{"examples":len(generated),"valid_action_format_count":valid_count,
            "valid_action_format_rate":valid_count/max(1,len(generated)),"action_accuracy":action_accuracy,
            "results":generated},
        "data_safety":{"supabase_read":False,"supabase_written":False,
            "protected_101_record_test_set_read":False,"original_general_qa_checkpoint_used_as_initialization":True},
        "limitations":["Synthetic validation measures protocol learning, not factual reasoning.",
            "The controller must still be tested against live corpus retrieval and unfamiliar questions.",
            "A successful training workflow does not establish reliable answers."]}
    (OUT/"celm-retrieval-control-training-report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":"completed","training_examples":len(train_data),
        "validation_examples":len(valid_data),"valid_action_format_rate":report["held_out_generation_diagnostics"]["valid_action_format_rate"],
        "action_accuracy":action_accuracy,"best_validation_loss":best},indent=2),flush=True)

if __name__=="__main__":
    try: main()
    except Exception as exc:
        print(f"CELM RETRIEVAL-CONTROL TRAINING FAILED: {exc}",file=sys.stderr); raise
