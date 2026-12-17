#!/usr/bin/env python3
"""Prepare an isolated QA-only experimental-learning v2-A dataset.

Read-only Supabase extraction. Only the approved QA pilot dataset is queried;
the reserved 101-record evaluation dataset is never queried.
"""
from __future__ import annotations
import hashlib, json, os, re, unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from supabase import create_client
from tokenizers import Tokenizer

PROJECT_URL=os.environ["SUPABASE_URL"]
SERVICE_KEY=os.environ["SUPABASE_SERVICE_ROLE_KEY"]
TOKENIZER_PATH=Path("tokenizer-artifact/celm-tokenizer.json")
OUT=Path("experimental-learning-v2a-output")
SOURCE_DATASET="05ed0fa6-6e6f-42ad-80d9-415c87abbc8f"
TARGET=400
TRAIN_TARGET=320
VALID_TARGET=80
MAX_SEQ=128
SEED="celm-experimental-learning-v2a-20261217"

def norm(s:str)->str:
    return re.sub(r"\s+"," ",unicodedata.normalize("NFC",s).strip()).casefold()

def parse(text:str):
    m=re.fullmatch(r"\s*Question:\s*(.*?)\s*Answer:\s*(.*?)\s*",text,re.S|re.I)
    if not m: return None
    q,a=m.group(1).strip(),m.group(2).strip()
    if not q or not a or len(q)<12 or len(q)>260 or len(a)<35 or len(a)>900: return None
    if len(a.split())<7 or len(a.split())>130: return None
    if re.search(r"(?:\b(?:TODO|placeholder|lorem ipsum)\b|\[insert|as an ai language model)",a,re.I): return None
    if len(set(norm(a).split()))<5: return None
    return q,a

def fetch_rows():
    client=create_client(PROJECT_URL,SERVICE_KEY)
    rows=[]; offset=0; page=1000
    while True:
        res=(client.schema("celm").from_("training_examples")
             .select("id,dataset_id,text_content,content_type,review_status,quality_status")
             .eq("dataset_id",SOURCE_DATASET).eq("review_status","approved")
             .eq("quality_status","passed").in_("content_type",["qa","instruction_qa"])
             .order("id").range(offset,offset+page-1).execute())
        part=res.data or []; rows.extend(part)
        print(f"Read approved source rows: {len(rows)}",flush=True)
        if len(part)<page: break
        offset+=page
    return rows

def main():
    if not TOKENIZER_PATH.is_file(): raise RuntimeError("Verified tokenizer v0.3 missing.")
    tok=Tokenizer.from_file(str(TOKENIZER_PATH))
    if tok.get_vocab_size()!=32000: raise RuntimeError("Tokenizer vocabulary mismatch.")
    rows=fetch_rows()
    candidates=[]
    seen=set()
    rejected={"format":0,"length_or_quality":0,"duplicate":0,"context":0}
    for r in rows:
        parsed=parse(r.get("text_content") or "")
        if not parsed:
            rejected["format"]+=1; continue
        q,a=parsed\n        q=q.replace("\\\\n", " ").strip()\n        if r["id"] in CURATED_REPAIRS:\n            q,a=CURATED_REPAIRS[r["id"]]\n        key=(norm(q),norm(a))
        if key in seen:
            rejected["duplicate"]+=1; continue
        prompt="CELM|Q:"+q+"|A:"
        pids=tok.encode(prompt).ids; aids=tok.encode(a).ids
        if len(pids)<2 or len(pids)+len(aids)+1>MAX_SEQ:
            rejected["context"]+=1; continue
        seen.add(key)
        digest=hashlib.sha256((SEED+"|"+r["id"]).encode()).hexdigest()
        candidates.append({"source_id":r["id"],"source_dataset_id":r["dataset_id"],
          "source_content_type":r["content_type"],"prompt":q,"completion":a,\n          "review_action":"manually_corrected" if r["id"] in CURATED_REPAIRS else "screened_no_change",
          "prompt_tokens":len(pids),"completion_tokens":len(aids),"stable_order":digest})
    candidates.sort(key=lambda x:x["stable_order"])
    selected=[]
    for item in candidates:
        qn=norm(item["prompt"])
        # Reject near-duplicate questions globally before making the split.
        if any(SequenceMatcher(None,qn,norm(x["prompt"])).ratio()>=0.93 for x in selected):
            rejected["duplicate"]+=1; continue
        selected.append(item)
        if len(selected)==TARGET: break
    if len(selected)<TARGET:
        raise RuntimeError(f"Only {len(selected)} high-quality, context-fitting unique QA records found; target is {TARGET}. Refusing to train on a smaller set.")
    # Stable stratified 80/20 split by source content type.
    groups={}
    for x in selected: groups.setdefault(x["source_content_type"],[]).append(x)
    train=[]; valid=[]
    for group in groups.values():
        group.sort(key=lambda x:x["stable_order"])
        n=max(1,round(len(group)*0.2))
        valid.extend(group[:n]); train.extend(group[n:])
    # Correct exact target sizes deterministically if strata rounding differs.
    train.sort(key=lambda x:x["stable_order"]); valid.sort(key=lambda x:x["stable_order"])
    if len(valid)>VALID_TARGET:
        moved=valid[VALID_TARGET:]; valid=valid[:VALID_TARGET]; train.extend(moved)
    elif len(valid)<VALID_TARGET:
        move=train[:VALID_TARGET-len(valid)]; train=train[len(move):]; valid.extend(move)
    if len(train)!=TRAIN_TARGET or len(valid)!=VALID_TARGET:
        raise RuntimeError(f"Unexpected split: train={len(train)}, validation={len(valid)}")
    def clean(x):
        return {k:x[k] for k in ("source_id","source_dataset_id","source_content_type","prompt","completion","prompt_tokens","completion_tokens","review_action")}
    train=[clean(x) for x in train]; valid=[clean(x) for x in valid]
    OUT.mkdir(parents=True,exist_ok=True)
    for name,data in (("train.jsonl",train),("validation.jsonl",valid)):
        (OUT/name).write_text("".join(json.dumps(x,ensure_ascii=False)+chr(10) for x in data),encoding="utf-8")
    report={"experiment":"CELM experimental learning v2-A","status":"prepared_not_trained",
      "capability":"natural-language question answering; source includes qa and instruction_qa records in question-answer format",
      "source":{"dataset_id":SOURCE_DATASET,"approved_records_read":len(rows),
        "query_filters":["review_status=approved","quality_status=passed","content_type in (qa,instruction_qa)"],
        "reserved_101_evaluation_dataset_queried":False},
      "dataset":{"total":len(selected),"training":len(train),"validation":len(valid),
        "train_by_content_type":{k:sum(x["source_content_type"]==k for x in train) for k in sorted(set(x["source_content_type"] for x in train))},
        "validation_by_content_type":{k:sum(x["source_content_type"]==k for x in valid) for k in sorted(set(x["source_content_type"] for x in valid))},
        "max_sequence_tokens":MAX_SEQ,"truncated_completions":0,"prompt_completion_alignment":"CELM|Q:<question>|A:<complete answer>",\n        "review_actions":{"manually_corrected":sum(x["review_action"]=="manually_corrected" for x in selected),"screened_no_change":sum(x["review_action"]=="screened_no_change" for x in selected)}},
      "rejections":rejected,"tokenizer":{"version":"celm-byte-bpe-0.3","vocab_size":tok.get_vocab_size(),"retrained":False},
      "isolation":{"supabase_writes":False,"main_corpus_modified":False,"base_checkpoint_modified":False,
        "retrieval_control_records_included":False,"reserved_101_evaluation_records_used":False,"corrections_written_to_source":False},
      "records":[{"source_id":x["source_id"],"split":"train"} for x in train]+[{"source_id":x["source_id"],"split":"validation"} for x in valid]}
    (OUT/"preparation-report.json").write_text(json.dumps(report,indent=2)+chr(10),encoding="utf-8")
    print(json.dumps({"result":"success","training":len(train),"validation":len(valid),
      "source_rows_read":len(rows),"rejections":rejected,"status":"prepared_not_trained"},indent=2),flush=True)

if __name__=="__main__": main()
