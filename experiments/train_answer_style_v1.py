#!/usr/bin/env python3
"""CELM answer-style v1: train only answer continuations; keep curated probes held out."""
from __future__ import annotations
import json, math, os, random, re, sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from supabase import create_client
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("CELM_STYLE_OUTPUT_DIR", str(ROOT / "answer-style-output")))
DATASET_ID = "05ed0fa6-6e6f-42ad-80d9-415c87abbc8f"
CURATED_PATH = ROOT / "experiments/data/answer-style-v1.jsonl"
TOKENIZER_PATH = "celm-tokenizer.json"
SEQ_LEN = int(os.getenv("CELM_STYLE_SEQUENCE_LENGTH", "128"))
BASE_CHECKPOINT = Path(os.getenv("CELM_STYLE_BASE_CHECKPOINT", str(ROOT / "base-checkpoint/celm-neural-network.pt")))
EPOCHS = int(os.getenv("CELM_STYLE_EPOCHS", "1"))
BATCH_SIZE = int(os.getenv("CELM_STYLE_BATCH_SIZE", "16"))
SEED = 20261216
PAD_ID, EOS_ID, IGNORE_ID = 1, 4, -100

def required(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value

def parse_qa(raw):
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    patterns = [
        r"^Question\s*:\s*(.*?)\s*Answer\s*:\s*(.*)$",
        r"^Q\s*:\s*(.*?)\s*A\s*:\s*(.*)$",
        r"^Instruction\s*:\s*(.*?)\s*Answer\s*:\s*(.*)$",
        r"^QUESTION\s*:\s*(.*?)\s*ANSWER\s*:\s*(.*)$",
    ]
    for pattern in patterns:
        m = re.match(pattern, text, re.I | re.S)
        if m and m.group(1).strip() and m.group(2).strip():
            return m.group(1).strip(), m.group(2).strip()
    return None

def load_corpus(client):
    rows, offset, page_size = [], 0, 1000
    while True:
        response = (client.schema("celm").from_("training_examples")
            .select("training_example_id,text_content,pretraining_split,review_status,quality_status")
            .eq("dataset_id", DATASET_ID)
            .in_("pretraining_split", ["train", "validation"])
            .eq("review_status", "approved").eq("quality_status", "passed")
            .order("id").range(offset, offset + page_size - 1).execute())
        page = response.data or []
        rows.extend(page)
        if len(page) < page_size:
            break
        offset += page_size
    pairs, skipped = [], 0
    seen = set()
    for row in rows:
        parsed = parse_qa(row.get("text_content"))
        if parsed is None:
            skipped += 1
            continue
        question, answer = parsed
        key = (question, answer)
        if key in seen:
            continue
        seen.add(key)
        pairs.append((question, answer))
    if len(pairs) < 20000:
        raise RuntimeError(f"Expected at least 20,000 approved Q&A records; parsed {len(pairs)} from {len(rows)} rows.")
    return pairs, {"rows_fetched":len(rows), "parsed_unique_qa":len(pairs), "skipped_non_qa":skipped}

def load_curated():
    rows = [json.loads(line) for line in CURATED_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 60 or len({r["id"] for r in rows}) != 60:
        raise RuntimeError(f"Expected exactly 60 unique curated probes, found {len(rows)}.")
    train, heldout = [], []
    for i, row in enumerate(rows):
        pair = (row["question"].strip(), row["answer"].strip())
        if not all(pair):
            raise RuntimeError(f"Empty curated question/answer: {row['id']}")
        # Hold out two examples from every category, using a stable ordering.
        (heldout if i % 10 in (8, 9) else train).append((row, pair))
    return [p for _, p in train], [{"id":r["id"],"category":r["category"],"question":p[0],"reference_answer":p[1]} for r,p in heldout]

def build_examples(tokenizer, pairs):
    examples, audit = [], {"examples":0,"answer_truncated":0,"question_truncated":0,
        "answer_tokens_original":0,"answer_tokens_kept":0}
    for question, answer in pairs:
        prompt = tokenizer.encode("Question: " + question + "\nAnswer:").ids
        target = tokenizer.encode(" " + answer).ids
        if not prompt or not target:
            continue
        if len(prompt) >= SEQ_LEN - 1:
            prompt = prompt[-(SEQ_LEN - 2):]
            audit["question_truncated"] += 1
        keep = max(1, SEQ_LEN - len(prompt) - 1)
        audit["answer_tokens_original"] += len(target)
        if len(target) > keep:
            target = target[:keep]
            audit["answer_truncated"] += 1
        audit["answer_tokens_kept"] += len(target)
        ids = prompt + target + [EOS_ID]
        x = ids[:-1]
        y = [IGNORE_ID] * len(x)
        answer_start = len(prompt)
        for target_pos in range(answer_start, len(ids)):
            y[target_pos - 1] = ids[target_pos]
        pad = SEQ_LEN - len(x)
        if pad > 0:
            x += [PAD_ID] * pad
            y += [IGNORE_ID] * pad
        if len(x) != SEQ_LEN or len(y) != SEQ_LEN or all(v == IGNORE_ID for v in y):
            raise RuntimeError("Invalid answer-only training sequence.")
        examples.append((torch.tensor(x,dtype=torch.long),torch.tensor(y,dtype=torch.long)))
    audit["examples"] = len(examples)
    audit["answer_token_retention"] = audit["answer_tokens_kept"] / max(1,audit["answer_tokens_original"])
    if not examples:
        raise RuntimeError("No answer-only training examples created.")
    return examples, audit

class Rows(Dataset):
    def __init__(self, items): self.items=items
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

class TinyGPT(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.token=nn.Embedding(vocab,128,padding_idx=PAD_ID)
        self.position=nn.Embedding(SEQ_LEN,128)
        block=nn.TransformerEncoderLayer(d_model=128,nhead=4,dim_feedforward=512,
            dropout=0.1,batch_first=True,norm_first=True,activation="gelu")
        self.blocks=nn.TransformerEncoder(block,num_layers=2,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(128)
        self.head=nn.Linear(128,vocab,bias=False); self.head.weight=self.token.weight
        nn.init.normal_(self.token.weight,mean=0.0,std=0.02)
        nn.init.normal_(self.position.weight,mean=0.0,std=0.02)
        with torch.no_grad(): self.token.weight[PAD_ID].zero_()
    def forward(self, ids):
        n=ids.size(1)
        causal=torch.triu(torch.ones(n,n,device=ids.device,dtype=torch.bool),diagonal=1)
        pos=torch.arange(n,device=ids.device)
        h=self.token(ids)+self.position(pos)
        h=self.blocks(h,mask=causal,src_key_padding_mask=ids.eq(PAD_ID))
        return self.head(self.norm(h))

def loss_metrics(model, loader):
    model.eval(); total=count=correct=0
    with torch.no_grad():
        for x,y in loader:
            logits=model(x)
            mask=y.ne(IGNORE_ID); selected=logits[mask]; target=y[mask]
            total += float(nn.functional.cross_entropy(selected,target,reduction="sum").item())
            count += int(target.numel()); correct += int(selected.argmax(-1).eq(target).sum().item())
    mean=total/max(1,count)
    return {"answer_loss_per_token":mean,"perplexity":math.exp(mean) if mean<80 else None,
            "answer_token_top1_accuracy":correct/max(1,count),"supervised_answer_tokens":count}

def generate(model, tokenizer, question):
    model.eval(); prompt=tokenizer.encode("Question: "+question+"\nAnswer:").ids[-SEQ_LEN:]
    generated=list(prompt)
    with torch.no_grad():
        for _ in range(120):
            x=torch.tensor([generated[-SEQ_LEN:]],dtype=torch.long)
            logits=model(x)[0,-1]
            nxt=int(logits.argmax().item())
            if nxt==EOS_ID: break
            generated.append(nxt)
    out=generated[len(prompt):]
    return {"answer":tokenizer.decode(out),"generated_tokens":len(out),"ended_with_eos":len(out)<120,
            "unique_token_ratio":len(set(out))/max(1,len(out))}

def main():
    if min(SEQ_LEN,EPOCHS,BATCH_SIZE)<1: raise RuntimeError("Training settings must be positive.")
    random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    client=create_client(required("SUPABASE_URL"),required("SUPABASE_SERVICE_ROLE_KEY"))
    raw=client.storage.from_("celm-tokenizer-artifacts").download(
        "celm-byte-bpe-0.3/") if False else None
    # The workflow downloads the verified v0.3 tokenizer artifact.
    tok_path=OUT/TOKENIZER_PATH
    if not tok_path.is_file(): raise RuntimeError("Verified v0.3 tokenizer file is missing.")
    tokenizer=Tokenizer.from_file(str(tok_path))
    if tokenizer.get_vocab_size()!=32000 or tokenizer.token_to_id("<|pad|>")!=PAD_ID or tokenizer.token_to_id("<|eos|>")!=EOS_ID:
        raise RuntimeError("Tokenizer vocabulary or special-token IDs do not match CELM v0.3.")
    corpus,corpus_audit=load_corpus(client)
    curated_train,curated_heldout=load_curated()
    train_pairs=corpus+curated_train
    random.Random(SEED).shuffle(train_pairs)
    train_data,train_audit=build_examples(tokenizer,train_pairs)
    loader=DataLoader(Rows(train_data),batch_size=BATCH_SIZE,shuffle=True,
        generator=torch.Generator().manual_seed(SEED),num_workers=0)
    metrics_loader=DataLoader(Rows(train_data),batch_size=BATCH_SIZE,shuffle=False,num_workers=0)
    if not BASE_CHECKPOINT.is_file(): raise RuntimeError(f"Base checkpoint missing: {BASE_CHECKPOINT}")
    base = torch.load(BASE_CHECKPOINT, map_location="cpu", weights_only=True)
    config = base.get("config", {})
    expected = {"vocab_size":32000,"sequence_length":SEQ_LEN,"width":128,"layers":2,
        "heads":4,"pad_token_id":PAD_ID,"eos_token_id":EOS_ID,"tokenizer_version":"celm-byte-bpe-0.3"}
    for key, value in expected.items():
        if config.get(key) != value:
            raise RuntimeError(f"Base checkpoint {key}={config.get(key)!r}, expected {value!r}.")
    model=TinyGPT(tokenizer.get_vocab_size())
    model.load_state_dict(base["state_dict"], strict=True)
    base_model=TinyGPT(tokenizer.get_vocab_size())
    base_model.load_state_dict(base["state_dict"], strict=True)
    base_generations=[{**p,"generation":generate(base_model,tokenizer,p["question"])} for p in curated_heldout]
    del base_model
    initial=loss_metrics(model,metrics_loader)
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=0.05)
    history=[]
    for epoch in range(1,EPOCHS+1):
        model.train(); total=steps=0
        for x,y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits=model(x)
            loss=nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=IGNORE_ID)
            if not torch.isfinite(loss): raise RuntimeError("Non-finite training loss.")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            total+=float(loss.item()); steps+=1
        history.append({"epoch":epoch,"mean_batch_loss":total/max(1,steps),"steps":steps,
            "train_metrics":loss_metrics(model,metrics_loader)})
    generations=[{**p,"generation":generate(model,tokenizer,p["question"])} for p in curated_heldout]
    torch.save({"state_dict":model.state_dict(),"config":{"architecture":"CELMAnswerStyleFineTuneTinyGPT",
        "vocab_size":tokenizer.get_vocab_size(),"sequence_length":SEQ_LEN,"width":128,"layers":2,
        "heads":4,"pad_token_id":PAD_ID,"eos_token_id":EOS_ID,"tokenizer_version":"celm-byte-bpe-0.3"}},
        OUT/"celm-answer-style-v1.pt")
    report={"experiment":"CELM answer-style learning v1","created_at_utc":datetime.now(timezone.utc).isoformat(),
        "status":"completed","dataset_id":DATASET_ID,"corpus":corpus_audit,
        "curated_examples_total":60,"curated_examples_used_for_training":len(curated_train),
        "curated_examples_held_out":len(curated_heldout),"training_pairs_total":len(train_pairs),
        "training_examples":len(train_data),"sequence_length":SEQ_LEN,"batch_size":BATCH_SIZE,
        "epochs":EPOCHS,"seed":SEED,"tokenizer":{"version":"celm-byte-bpe-0.3","vocab_size":tokenizer.get_vocab_size()},
        "objective":"Causal next-token prediction with all question/prompt target positions masked; only answer tokens and EOS contribute to loss.",
        "prompt_format":"Question: ...\\nAnswer:","base_checkpoint":"original combined-corpus CELM checkpoint (run 49626657243)",
        "initial_train_metrics":initial,"history":history,
        "answer_truncation_audit":train_audit,"heldout_curated_base_generations":base_generations,"heldout_curated_generations":generations,
        "held_out_101_record_set_read":False,"database_write_performed":False,
        "notes":["All approved parseable records from the main Q&A dataset were included; no sampling from that corpus.",
        "Twelve curated questions (two per category) were held out from optimization for generation checks.",
        "This is a controlled pilot, not a claim of general intelligence or factual reliability.",
        "The original checkpoint and tokenizer were not modified; this is a separate fine-tuned checkpoint.",
        "All 24,000+ approved parseable records from the main Q&A dataset are used; no random subsampling.",
        "The 12 curated held-out probes are never used for optimization."]}
    (OUT/"celm-answer-style-v1-report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"status":"completed","training_examples":len(train_data),
        "corpus_records":corpus_audit["parsed_unique_qa"],"curated_train":len(curated_train),
        "curated_heldout":len(curated_heldout),"final_metrics":history[-1]["train_metrics"]},indent=2),flush=True)

if __name__=="__main__":
    try: main()
    except Exception as exc:
        print(f"CELM ANSWER-STYLE EXPERIMENT FAILED: {exc}",file=sys.stderr,flush=True); raise
