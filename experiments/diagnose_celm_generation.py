#!/usr/bin/env python3
"""Read-only unfamiliar-question evaluation of the preserved CELM baseline."""
import json, os, random, re
from pathlib import Path
import torch
from tokenizers import Tokenizer
from torch import nn

# Keep diagnostics self-contained: importing the training entrypoint also imports
# Supabase, which is unnecessary for a read-only checkpoint evaluation.
SEQ_LEN, PAD_ID, EOS_ID = 256, 1, 4

class TinyGPT(nn.Module):
    def __init__(self, vocab_size, seq_len, width=128, layers=2, heads=4):
        super().__init__()
        self.token = nn.Embedding(vocab_size, width, padding_idx=PAD_ID)
        self.position = nn.Embedding(seq_len, width)
        layer = nn.TransformerEncoderLayer(d_model=width, nhead=heads,
            dim_feedforward=width*4, dropout=0.1, batch_first=True,
            norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab_size, bias=False)
        self.head.weight = self.token.weight
        nn.init.normal_(self.token.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token.weight[PAD_ID].zero_()

    def forward(self, ids):
        length = ids.size(1)
        causal = torch.triu(torch.ones(length, length, device=ids.device, dtype=torch.bool), diagonal=1)
        padding = ids.eq(PAD_ID)
        x = self.token(ids) + self.position(torch.arange(length, device=ids.device))
        return self.head(self.norm(self.blocks(x, mask=causal, src_key_padding_mask=padding)))

def generate(model, tokenizer, question):
    model.eval()
    prompt_ids = tokenizer.encode("Question: " + question + "\\nAnswer:").ids[-SEQ_LEN:]
    generated = list(prompt_ids)
    ended = False
    with torch.no_grad():
        for _ in range(96):
            context = torch.tensor([generated[-SEQ_LEN:]], dtype=torch.long)
            logits = model(context)[0, -1]
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite logits during greedy generation.")
            next_id = int(logits.argmax().item())
            if next_id == EOS_ID:
                ended = True
                break
            generated.append(next_id)
    continuation = generated[len(prompt_ids):]
    return {"question": question, "generated_answer": tokenizer.decode(continuation).strip(),
            "generated_tokens": len(continuation), "ended_with_eos": ended,
            "unique_token_ratio": len(set(continuation)) / max(1, len(continuation))}

BASELINE = Path(os.getenv("CELM_BASELINE_DIR", "baseline"))
OUT = Path(os.getenv("CELM_DIAGNOSTIC_OUTPUT_DIR", "diagnostic-output"))
SEED = 20261211

# Authored specifically for evaluation; these prompts are not fetched from training/validation rows.
CASES = [
("mathematics","A shop reduces a 240,000-shilling item by 15%. What is the sale price? Explain the calculation.", "15% of 240,000 is 36,000; subtract discount; 204,000 shillings."),
("mathematics","A tank is 3/5 full. After adding 24 litres it becomes 4/5 full. What is its capacity?", "The added 24 litres represents 1/5; capacity is 120 litres."),
("mathematics","Explain why dividing by zero is undefined, using a simple example.", "Division asks how many groups; no number multiplied by zero gives a nonzero dividend; distinguish 0/5 from 5/0."),
("mathematics","A bus travels 150 km in 2.5 hours. Find its average speed and explain what the result means.", "Average speed = distance/time = 60 km/h; average not necessarily constant speed."),
("science","Why does a metal spoon feel colder than a wooden spoon in the same room?", "Both at same temperature; metal conducts heat away from skin faster; sensation is heat transfer."),
("science","Explain how the water cycle can return water from the ocean to land.", "Evaporation, condensation/clouds, wind transport, precipitation, runoff/infiltration."),
("science","What would happen to a simple food chain if its primary producer population sharply decreased?", "Less energy/food at base; consumers decline or shift; effects propagate; depends on alternatives."),
("science","Why do we see lightning before hearing thunder?", "Light travels much faster than sound; both produced by same event; delay depends on distance."),
("biology","How are the roles of roots and leaves different in a typical green plant?", "Roots anchor/absorb water/minerals; leaves capture light and exchange gases/photosynthesis."),
("biology","Why can antibiotics treat many bacterial infections but not ordinary viral infections?", "Different biological structures/processes; antibiotics target bacterial processes; viruses replicate using host cells; don't use antibiotics for viruses."),
("computing","A program works for a list of 10 numbers but becomes very slow for 1 million. What should a developer investigate?", "Algorithmic complexity, nested loops/data structures, profiling, I/O/database/network; measure before optimizing."),
("computing","Explain the difference between encryption and hashing, and give one use for each.", "Encryption reversible with key for confidentiality; hashing one-way fixed digest for integrity/password verification; salt for passwords."),
("computing","Why is binary search not reliable on an unsorted list?", "Requires sorted order to discard half based on comparison; sort first or use linear search."),
("computing","A website shows old information after a user saves changes. Give several possible causes to investigate.", "Persistence/API errors, cache, stale client state, race/async, wrong record/environment; inspect network/logs/database."),
("history","Why do historians compare multiple independent sources when studying an event?", "Reduce bias/errors; corroboration; different perspectives; assess provenance/context; sources can disagree."),
("geography","How can deforestation in a mountain watershed affect communities downstream?", "Less interception/root stability; erosion/sediment, runoff/flooding, reduced water quality/flow regulation; context matters."),
("economics","Explain how a shortage can affect the price of a product when demand stays similar.", "Supply falls relative to demand; upward price pressure; not guaranteed if controls/substitutes/other factors."),
("economics","What is the difference between revenue and profit for a small business?", "Revenue is sales income; profit is revenue minus costs; example."),
("civics","Why are independent courts important in a system of government?", "Interpret law, resolve disputes, check unlawful actions, protect rights; impartiality/rule of law."),
("agriculture","Why might rotating crops help maintain soil productivity?", "Different nutrient demands/root structures; break pest/disease cycles; legumes may add nitrogen; not universal."),
("environment","Explain one way wetlands can reduce flood damage and one limitation.", "Store/slow water, absorb runoff; finite capacity, degraded/urbanized wetlands, extreme floods."),
("language","What is the difference between a claim and evidence in an argument?", "Claim is asserted conclusion; evidence is support/data/examples; reasoning connects evidence to claim."),
("logic","All tulips are plants. Some plants grow in shade. Can we conclude that some tulips grow in shade? Explain.", "No; overlap between tulips and shade-growing plants not established."),
("logic","A farmer has chickens and goats: 12 heads and 32 legs. How many goats are there? Show the reasoning.", "Let g goats, c chickens; g+c=12, 4g+2c=32; g=4, c=8."),
("practical","A phone becomes hot while charging. Give safe first steps and explain what not to do.", "Unplug if unusually hot, stop use, ventilate, use approved charger, inspect damage; don't cover/cool with water/open battery; service if recurring."),
("practical","A community wants to reduce mosquito breeding near homes. Suggest practical measures and explain why they help.", "Remove/cover standing water, clean containers/drains, screens/nets, local public-health guidance; larvae need standing water."),
("multi-step","A school library has 500 books. It buys 80, lends 125, then receives 40 returned books. How many are currently available if all other books remain on shelves?", "500+80-125+40=495; clarify returned books are available."),
("comparison","Compare renewable and non-renewable energy sources, including one advantage and one limitation of each.", "Renewable replenished on human timescales (solar/wind); variable/location/storage; nonrenewable finite (coal/oil/gas); dispatchable/energy dense but emissions/depletion."),
("causal reasoning","A town adds streetlights and crime later falls. Why is this alone insufficient to prove the lights caused the fall?", "Correlation not causation; confounders, trends, policing, reporting; compare controls/before-after evidence."),
("explanation","Explain photosynthesis to a 12-year-old without using unexplained scientific jargon.", "Plants use light energy, water and carbon dioxide to make sugars; oxygen released; accessible explanation.")
]

def sample(model, tokenizer, question):
    model.eval()
    prompt_ids = tokenizer.encode("Question: " + question + "\nAnswer:").ids[-SEQ_LEN:]
    generated = list(prompt_ids)
    ended = False
    torch.manual_seed(SEED)
    with torch.no_grad():
        for _ in range(128):
            x = torch.tensor([generated[-SEQ_LEN:]], dtype=torch.long)
            logits = model(x)[0,-1].float()
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite logits")
            for tid in set(generated[len(prompt_ids):]):
                if logits[tid] > 0: logits[tid] /= 1.15
                else: logits[tid] *= 1.15
            logits /= 0.8
            values, indices = torch.topk(logits, min(40, logits.numel()))
            filtered = torch.full_like(logits, float("-inf")); filtered[indices] = values
            nxt = int(torch.multinomial(torch.softmax(filtered, dim=-1),1).item())
            if nxt == EOS_ID: ended=True; break
            generated.append(nxt)
    cont=generated[len(prompt_ids):]
    answer=tokenizer.decode(cont).strip()
    words=re.findall(r"[a-z0-9]+",answer.lower())
    return {"answer":answer,"generated_tokens":len(cont),"ended_with_eos":ended,
            "unique_token_ratio":len(set(cont))/max(1,len(cont)),
            "repeated_4gram_count":sum(1 for n in set(tuple(words[i:i+4]) for i in range(max(0,len(words)-3))) if words.count(" ".join(n))>1)}

def main():
    random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    cp=BASELINE/"celm-combined-best-checkpoint.pt"
    tp=BASELINE/"celm-tokenizer.json"
    if not cp.exists() or not tp.exists(): raise RuntimeError("Baseline checkpoint/tokenizer missing")
    tokenizer=Tokenizer.from_file(str(tp))
    if tokenizer.get_vocab_size()!=19474 or tokenizer.token_to_id("<|pad|>")!=PAD_ID or tokenizer.token_to_id("<|eos|>")!=EOS_ID:
        raise RuntimeError("Tokenizer vocabulary/special-token mismatch")
    checkpoint=torch.load(cp,map_location="cpu",weights_only=False)
    cfg=checkpoint["config"]
    model=TinyGPT(cfg["vocab_size"],cfg["sequence_length"],width=cfg["width"],layers=cfg["layers"],heads=cfg["heads"])
    model.load_state_dict(checkpoint["state_dict"])
    rows=[]
    for domain,question,key in CASES:
        rows.append({"domain":domain,"question":question,"reference_key_points":key,
                     "greedy":generate(model,tokenizer,question),
                     "sampled":sample(model,tokenizer,question)})
    report={"experiment":"CELM authored unfamiliar-question evaluation",
            "baseline_run_id":"48621504377","architecture":cfg,
            "question_count":len(rows),"domains":sorted(set(x[0] for x in CASES)),
            "questions_authored_for_this_evaluation":True,
            "training_or_validation_rows_used_as_questions":False,
            "protected_101_record_test_read":False,
            "training_performed":False,"database_written":False,
            "scoring_note":"Reference key points are provided for independent human scoring. Automated lexical overlap is deliberately not treated as factual correctness.",
            "results":rows}
    (OUT/"celm-unfamiliar-question-evaluation.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"status":"completed","questions":len(rows),"domains":report["domains"]}),flush=True)

if __name__=="__main__": main()
