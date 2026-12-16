#!/usr/bin/env python3
"""Read-only readiness audit for CELM's complete corpus and retrieval-control records."""
import hashlib, json, os, re, unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from supabase import create_client

def need(k):
    v=os.getenv(k,"").strip()
    if not v: raise RuntimeError("Missing "+k)
    return v

def norm(s):
    return unicodedata.normalize("NFC", re.sub(r"[ \t\n\r\f\v]+"," ",s.strip(" ")))

def pages(client, schema, table, select, filters=None):
    out=[]; offset=0
    while True:
        q=client.schema(schema).from_(table).select(select).order("id" if table=="training_examples" else "content_hash").range(offset,offset+999)
        for method,args in (filters or []):
            q=getattr(q,method)(*args)
        page=q.execute().data or []
        out.extend(page)
        if len(page)<1000: return out
        offset+=1000

def main():
    c=create_client(need("SUPABASE_URL"),need("SUPABASE_SERVICE_ROLE_KEY"))
    # Same canonical snapshots used by the verified full-corpus trainer.
    a=pages(c,"celm","tokenizer_training_snapshot_v1","training_example_id,dataset_id,text_content,content_hash,char_count")
    b=pages(c,"celm","tokenizer_validation_snapshot_v1","training_example_id,dataset_id,text_content,content_hash,char_count")
    rows=a+b; unique={}
    for r in rows:
        t=r.get("text_content"); h=r.get("content_hash")
        if not isinstance(t,str) or not t.strip() or not isinstance(h,str) or hashlib.sha256(norm(t).encode()).hexdigest()!=h:
            raise RuntimeError("Corpus text/hash integrity failure at "+str(r.get("training_example_id")))
        if r.get("char_count")!=len(t): raise RuntimeError("Character count mismatch")
        if h in unique and norm(unique[h]["text_content"])!=norm(t): raise RuntimeError("Hash collision/inconsistent duplicate")
        unique.setdefault(h,r)
    retrieval=pages(c,"celm","training_examples","id,text_content,review_status,quality_status,pretraining_split,content_type",
        [("eq",("dataset_id","2c970cf3-90cd-4f42-90c5-ee4800e4db12")),("eq",("review_status","approved")),("eq",("quality_status","passed"))])
    patterns={
      "no_search":r"Retrieval-control policy \(no_search\)",
      "conflict":r"Retrieval-control policy \(conflict\)",
      "iterate":r"Retrieval-control policy \(iterate\)",
      "unsupported":r"Retrieval-control policy \(unsupported\)",
      "decision":r"Retrieval-control decision:",
      "retrieval_mode":r"Retrieval mode:",
      "explicit_json_or_action":r'"action"\s*:\s*"(?:search_internal|search_web|read_webpage|answer|insufficient)"',
    }
    counts=Counter()
    for r in retrieval:
        t=r["text_content"]
        matched=[k for k,p in patterns.items() if re.search(p,t,re.I)]
        if not matched: counts["unclassified"]+=1
        else:
            for k in matched: counts[k]+=1
    report={
      "status":"ready_for_training_design" if len(unique)==37616 and len(rows)==37816 and len(retrieval)==2000 else "integrity_or_count_review_required",
      "created_at_utc":datetime.now(timezone.utc).isoformat(),
      "corpus":{"raw_snapshot_rows":len(rows),"unique_hashes":len(unique),"duplicate_overlap":len(rows)-len(unique),
        "unique_characters":sum(len(r["text_content"]) for r in unique.values()),
        "snapshot_a_records":len(a),"snapshot_b_records":len(b),
        "dataset_counts_unique":dict(Counter(str(r["dataset_id"]) for r in unique.values()))},
      "retrieval_control":{"approved_passed_rows":len(retrieval),"pattern_counts":dict(counts),
        "explicit_structured_action_records":counts["explicit_json_or_action"],
        "note":"Policy prose is not treated as an exact executable JSON target. Unlabelled/mixed records require reviewed conversion before controller training."},
      "evaluation_records_reserved":101,"evaluation_records_queried":False,
      "tokenizer_retrained":False,"supabase_modified":False,
      "training_started":False,
    }
    Path("celm-retrieval-data-readiness.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)
    if report["status"]!="ready_for_training_design": raise RuntimeError("Corpus audit did not match expected integrity counts.")
if __name__=="__main__": main()
