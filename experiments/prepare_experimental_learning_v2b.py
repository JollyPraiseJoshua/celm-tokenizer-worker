#!/usr/bin/env python3
"""Prepare an isolated, multi-source CELM conversational QA experiment (v2-B).

Reads only approved/passed QA rows from the 25k general dataset and the
10,004-record conversational dataset. Never queries the reserved 101 eval set
or writes to Supabase. Splits at source-record level to prevent turn leakage.
"""
from __future__ import annotations
import hashlib, json, os, re, unicodedata
from pathlib import Path
from supabase import create_client
from tokenizers import Tokenizer

PROJECT_URL=os.environ["SUPABASE_URL"]
SERVICE_KEY=os.environ["SUPABASE_SERVICE_ROLE_KEY"]
TOKENIZER_PATH=Path("tokenizer-artifact/celm-tokenizer.json")
OUT=Path("experimental-learning-v2b-output")
DATASETS=[
    ("05ed0fa6-6e6f-42ad-80d9-415c87abbc8f","single_turn_qa"),
    ("a8fe9d2a-768a-4a61-91b6-5e4c3bf27b98","conversational_qa"),
]
MAX_SEQ=128
SEED="celm-experimental-learning-v2b-20261217"

def norm(s:str)->str:
    return re.sub(r"\s+"," ",unicodedata.normalize("NFC",s).strip()).casefold()

def fetch_rows(client,dataset_id):
    rows=[]; offset=0; page=1000
    while True:
        res=(client.schema("celm").from_("training_examples")
             .select("id,dataset_id,text_content,content_type,review_status,quality_status")
             .eq("dataset_id",dataset_id).eq("review_status","approved")
             .eq("quality_status","passed").eq("content_type","qa")
             .order("id").range(offset,offset+page-1).execute())
        part=res.data or []; rows.extend(part)
        print(f"{dataset_id}: fetched {len(rows)} approved QA rows",flush=True)
        if len(part)<page: break
        offset+=page
    return rows

def parse_single_qa(text):
    m=re.fullmatch(r"\s*Question:\s*(.*?)\s*Answer:\s*(.*?)\s*",text,re.S|re.I)
    if not m: return None
    q,a=m.group(1).strip(),m.group(2).strip()
    return (q,a) if q and a else None

def parse_dialogue(text):
    matches=list(re.finditer(r"(?m)^(User|Assistant):[ \t]*",text))
    turns=[]
    for i,m in enumerate(matches):
        end=matches[i+1].start() if i+1<len(matches) else len(text)
        body=text[m.end():end].strip()
        if not body: continue
        turns.append((m.group(1),body))
    pairs=[]; history=[]
    i=0
    while i<len(turns)-1:
        role,msg=turns[i]
        next_role,next_msg=turns[i+1]
        if role=="User" and next_role=="Assistant":
            # Keep at most the immediately preceding completed exchange as context.
            context=history[-2:]
            prompt_turns=context+[("User",msg)]
            prompt="\n".join(f"{r}: {t}" for r,t in prompt_turns)
            pairs.append((prompt,next_msg))
            history.extend([("User",msg),("Assistant",next_msg)])
            i+=2
        else:
            i+=1
    return pairs

def main():
    if not TOKENIZER_PATH.is_file(): raise RuntimeError("Verified tokenizer v0.3 missing.")
    tok=Tokenizer.from_file(str(TOKENIZER_PATH))
    if tok.get_vocab_size()!=32000: raise RuntimeError("Tokenizer vocabulary mismatch.")
    pad=tok.token_to_id("<|pad|>"); eos=tok.token_to_id("<|eos|>")
    if pad is None or eos is None or pad==eos: raise RuntimeError("Invalid tokenizer special tokens.")
    client=create_client(PROJECT_URL,SERVICE_KEY)
    raw_counts={}; rejects={"malformed_single_turn":0,"malformed_dialogue":0,"context_overflow":0,"duplicate_pair":0}
    candidates=[]; seen=set(); source_record_splits={}
    for dataset_id,kind in DATASETS:
        rows=fetch_rows(client,dataset_id); raw_counts[dataset_id]=len(rows)
        for row in rows:
            rid=row["id"]; content=row.get("text_content") or ""
            if kind=="single_turn_qa":
                parsed=parse_single_qa(content)
                if not parsed:
                    rejects["malformed_single_turn"]+=1; continue
                pairs=[parsed]
            else:
                pairs=parse_dialogue(content)
                if not pairs:
                    rejects["malformed_dialogue"]+=1; continue
            split_digest=hashlib.sha256((SEED+"|split|"+dataset_id+"|"+rid).encode()).hexdigest()
            split="validation" if int(split_digest[:8],16)%10==0 else "train"
            source_record_splits[f"{dataset_id}:{rid}"]=split
            for turn_index,(prompt,completion) in enumerate(pairs):
                prompt=" ".join(prompt.split())
                completion=" ".join(completion.split())
                if not prompt or not completion: continue
                # Trim older dialogue context only; retain the current user turn.
                if kind=="conversational_qa" and "\nUser: " in prompt:
                    parts=prompt.split("\n")
                    while len(parts)>1 and len(tok.encode("CELM|Q:"+" ".join(parts)+"|A:").ids)+len(tok.encode(completion).ids)+1>MAX_SEQ:
                        parts.pop(0)
                    prompt=" ".join(parts)
                pids=tok.encode("CELM|Q:"+prompt+"|A:").ids
                aids=tok.encode(completion).ids
                if not pids or not aids or len(pids)+len(aids)+1>MAX_SEQ:
                    rejects["context_overflow"]+=1; continue
                pair_key=(norm(prompt),norm(completion))
                if pair_key in seen:
                    rejects["duplicate_pair"]+=1; continue
                seen.add(pair_key)
                source_key=f"{dataset_id}:{rid}:{turn_index}"
                candidates.append({
                    "source_id":source_key,"source_record_id":rid,
                    "source_dataset_id":dataset_id,"source_content_type":"qa",
                    "prompt":prompt,"completion":completion,
                    "prompt_tokens":len(pids),"completion_tokens":len(aids),
                    "source_kind":kind,"split":split
                })
    train=[x for x in candidates if x["split"]=="train"]
    valid=[x for x in candidates if x["split"]=="validation"]
    train_records={x["source_record_id"] for x in train}
    valid_records={x["source_record_id"] for x in valid}
    if train_records & valid_records: raise RuntimeError("Source-record leakage across train/validation.")
    if not train or not valid: raise RuntimeError("Empty training or validation split.")
    def clean(x):
        return {k:x[k] for k in ("source_id","source_record_id","source_dataset_id","source_content_type","prompt","completion","prompt_tokens","completion_tokens","source_kind")}
    OUT.mkdir(parents=True,exist_ok=True)
    for name,data in (("train.jsonl",train),("validation.jsonl",valid)):
        (OUT/name).write_text("".join(json.dumps(clean(x),ensure_ascii=False)+"\n" for x in data),encoding="utf-8")
    report={
      "experiment":"CELM experimental learning v2-B expanded conversational QA preparation",
      "status":"prepared_not_trained",
      "source_datasets":raw_counts,
      "selection_filters":["review_status=approved","quality_status=passed","content_type=qa"],
      "reserved_101_evaluation_dataset_queried":False,
      "retrieval_control_dataset_included":False,
      "tokenizer":{"version":"celm-byte-bpe-0.3","vocab_size":tok.get_vocab_size(),"retrained":False},
      "dataset":{
        "total_pairs":len(candidates),"training_pairs":len(train),"validation_pairs":len(valid),
        "training_source_records":len(train_records),"validation_source_records":len(valid_records),
        "train_single_turn_pairs":sum(x["source_kind"]=="single_turn_qa" for x in train),
        "train_conversation_turn_pairs":sum(x["source_kind"]=="conversational_qa" for x in train),
        "validation_single_turn_pairs":sum(x["source_kind"]=="single_turn_qa" for x in valid),
        "validation_conversation_turn_pairs":sum(x["source_kind"]=="conversational_qa" for x in valid),
        "max_sequence_tokens":MAX_SEQ,"truncated_completions":0,
        "source_record_overlap":0,"exact_prompt_completion_duplicates_removed":rejects["duplicate_pair"]
      },
      "rejections":rejects,
      "isolation":{"supabase_writes":False,"main_corpus_modified":False,"base_checkpoint_modified":False,
        "reserved_101_evaluation_records_read":False,"retrieval_control_records_included":False},
      "limitations":["Approved/passed is automated corpus status, not independent fact-checking of every answer.",
        "This preparation expands conversational QA only; retrieval-control training remains a separate experiment."]
    }
    (OUT/"preparation-report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"result":"success","status":"prepared_not_trained","dataset":report["dataset"],"rejections":rejects},indent=2),flush=True)

if __name__=="__main__": main()
