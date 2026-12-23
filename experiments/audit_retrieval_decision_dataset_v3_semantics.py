#!/usr/bin/env python3
"""Independent semantic-diversity screening for CELM retrieval decision datasets.
This detects template-only variation; it is not expert factual review.
"""
import argparse, collections, json, re, sys
from pathlib import Path
CATEGORIES = ["answer_from_sufficient_context","internal_corpus_first","current_or_external_web","image_retrieval","video_retrieval","read_candidate_webpage","refine_weak_search_query","iterative_retrieval","resolve_conflicting_sources","abstain_when_unsupported"]
def canon(x): return json.dumps(x, sort_keys=True, ensure_ascii=False)
def norm_question(q):
    q=re.sub(r"\s*Scenario:\s*.*$", "", q, flags=re.I)
    q=re.sub(r"\b(a|an|the)\b", " ", q.lower())
    q=re.sub(r"[^a-z0-9]+", " ", q)
    return re.sub(r"\s+", " ", q).strip()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("jsonl"); ap.add_argument("--output",default="semantic-audit.json"); a=ap.parse_args()
    groups=collections.defaultdict(list); errors=[]; total=0; ids=set()
    with open(a.jsonl,encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            if not line.strip(): continue
            total+=1
            try: x=json.loads(line)
            except Exception as e: errors.append(f"line {n}: invalid JSON: {e}"); continue
            if x.get("id") in ids: errors.append(f"line {n}: duplicate id {x.get('id')}")
            ids.add(x.get("id"))
            if x.get("category") not in CATEGORIES: errors.append(f"line {n}: unknown category {x.get('category')}")
            groups[x.get("category")].append(x)
    report={"records":total,"categories":{},"hard_errors":errors,"limitations":["Automated diversity metrics do not prove factual or semantic correctness.","Human review of representative examples and label appropriateness remains required."]}
    failed=[]
    for cat in CATEGORIES:
        rows=groups.get(cat,[])
        metrics={"records":len(rows),"normalized_question_variants":len({norm_question(r.get("state",{}).get("question","")) for r in rows}),"evidence_variants":len({canon(r.get("state",{}).get("evidence",[])) for r in rows}),"history_variants":len({canon(r.get("state",{}).get("history",[])) for r in rows}),"target_variants":len({canon(r.get("target",{})) for r in rows}),"payload_variants":len({canon(r.get("target",{}).get("payload")) for r in rows}),"action_variants":len({r.get("target",{}).get("action") for r in rows})}
        report["categories"][cat]=metrics
        for field,minimum in [("normalized_question_variants",100),("evidence_variants",10)]:
            if metrics[field]<minimum: failed.append(f"{cat}: {field}={metrics[field]} below {minimum}")
    report["passed"]=not errors and not failed; report["diversity_failures"]=failed
    Path(a.output).write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2,ensure_ascii=False)); sys.exit(0 if report["passed"] else 1)
if __name__=="__main__": main()
