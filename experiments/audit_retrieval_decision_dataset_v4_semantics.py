#!/usr/bin/env python3
"""Independent diversity and semantic-consistency screening; not expert factual validation."""
import argparse, collections, json, re, sys
from pathlib import Path
CATS=["answer_from_sufficient_context","internal_corpus_first","current_or_external_web","image_retrieval","video_retrieval","read_candidate_webpage","refine_weak_search_query","iterative_retrieval","resolve_conflicting_sources","abstain_when_unsupported"]
def canon(x): return json.dumps(x,sort_keys=True,ensure_ascii=False)
def norm(q):
 q=re.sub(r"\b\d+\b","N",q.lower()); q=re.sub(r"[^a-z0-9]+"," ",q); return re.sub(r"\s+"," ",q).strip()
def main():
 p=argparse.ArgumentParser();p.add_argument("jsonl");p.add_argument("--output",default="celm-retrieval-decision-making-v4-semantic-audit.json");a=p.parse_args()
 groups=collections.defaultdict(list);errors=[];seenids=set();total=0
 with open(a.jsonl,encoding="utf-8") as f:
  for n,line in enumerate(f,1):
   total+=1
   try:x=json.loads(line)
   except Exception as e:errors.append(f"line {n}: bad JSON {e}");continue
   if x.get("id") in seenids:errors.append(f"line {n}: duplicate id")
   seenids.add(x.get("id"));groups[x.get("category")].append(x)
 report={"records":total,"categories":{},"hard_errors":errors,"limitations":["Diversity metrics cannot certify semantic correctness.","Human review of stratified examples and adversarial cases remains necessary."]}
 failures=[]
 for c in CATS:
  rs=groups[c]; qs=[r.get("state",{}).get("question","") for r in rs]
  ev=[canon(r.get("state",{}).get("evidence",[])) for r in rs]
  hist=[canon(r.get("state",{}).get("history",[])) for r in rs]
  targets=[canon(r.get("target",{})) for r in rs]
  payloads=[canon(r.get("target",{}).get("payload")) for r in rs]
  queries=[r.get("target",{}).get("payload",{}).get("query","") for r in rs]
  families=[r.get("state",{}).get("scenario_family","") for r in rs]
  metrics={"records":len(rs),"unique_normalized_questions":len({norm(q) for q in qs}),"unique_exact_questions":len(set(qs)),"unique_evidence_states":len(set(ev)),"unique_histories":len(set(hist)),"unique_targets":len(set(targets)),"unique_payloads":len(set(payloads)),"unique_search_queries":len(set(queries)),"unique_scenario_families":len(set(families)),"max_exact_question_repeats":max(collections.Counter(qs).values(),default=0)}
  report["categories"][c]=metrics
  thresholds={"unique_normalized_questions":250,"unique_evidence_states":100,"unique_scenario_families":8}
  for k,m in thresholds.items():
   if metrics[k]<m:failures.append(f"{c}: {k}={metrics[k]} below {m}")
  if c in {"internal_corpus_first","current_or_external_web","image_retrieval","video_retrieval","refine_weak_search_query","iterative_retrieval"} and metrics["unique_search_queries"]<100:failures.append(f"{c}: too few query variants")
 report["diversity_failures"]=failures;report["passed"]=not errors and not failures
 Path(a.output).write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
 print(json.dumps(report,indent=2,ensure_ascii=False));sys.exit(0 if report["passed"] else 1)
if __name__=="__main__":main()
