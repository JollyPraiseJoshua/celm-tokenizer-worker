import json,hashlib,collections,sys
from pathlib import Path
p=Path("celm-retrieval-decision-making-v4.jsonl"); m=Path("celm-retrieval-decision-making-v4-manifest.json"); N=50200
cats={"answer_from_sufficient_context","internal_corpus_first","current_or_external_web","image_retrieval","video_retrieval","read_candidate_webpage","refine_weak_search_query","iterative_retrieval","resolve_conflicting_sources","abstain_when_unsupported"}
allow={"answer_from_sufficient_context":{None},"internal_corpus_first":{"search_internal"},"current_or_external_web":{"search_web"},"image_retrieval":{"search_images"},"video_retrieval":{"search_videos"},"read_candidate_webpage":{"read_webpage"},"refine_weak_search_query":{"search_web"},"iterative_retrieval":{"search_internal","search_web","search_images","search_videos","read_webpage"},"resolve_conflicting_sources":{"read_webpage"},"abstain_when_unsupported":{None}}
errs=[]; ids=set(); states=set(); counts=collections.Counter(); fam=collections.defaultdict(set); raw=p.read_bytes(); lines=raw.decode().splitlines()
for i,line in enumerate(lines,1):
 try:x=json.loads(line)
 except: errs.append(f"line {i}: invalid JSON"); continue
 c=x.get("category"); s=x.get("state",{}); t=x.get("target",{}); counts[c]+=1
 if c not in cats: errs.append(f"line {i}: unknown category"); continue
 if x.get("id") in ids: errs.append(f"line {i}: duplicate id")
 ids.add(x.get("id")); st=json.dumps(s,sort_keys=True,ensure_ascii=False)
 if st in states: errs.append(f"line {i}: duplicate state")
 states.add(st); fam[c].add(s.get("scenario_family"))
 if t.get("action") not in allow[c]: errs.append(f"line {i}: action/category mismatch")
 if not s.get("question") or not s.get("evidence") or not x.get("rationale"): errs.append(f"line {i}: missing question/evidence/rationale")
 if x.get("synthetic") is not True or x.get("observations_are_simulated") is not True: errs.append(f"line {i}: synthetic disclosure missing")
 if c=="answer_from_sufficient_context":
  e=s["evidence"][0]
  if e.get("kind")!="user_supplied_passage" or e.get("content")!=t.get("supported_claim") or e.get("simulated") is not False: errs.append(f"line {i}: direct evidence mismatch")
 if c=="iterative_retrieval":
  h=s.get("history",[])
  if len(h)!=1 or h[0].get("status")!="partial" or h[0].get("observation")!=s["evidence"][0].get("remaining_gap") or h[0].get("action")==t.get("action"): errs.append(f"line {i}: iterative history/action mismatch")
 if c=="resolve_conflicting_sources":
  es=s["evidence"]
  if len(es)!=2 or es[0].get("reported_value")==es[1].get("reported_value") or len(t.get("payload",{}).get("urls",[]))!=2: errs.append(f"line {i}: conflict mismatch")
 if c=="refine_weak_search_query":
  e=s["evidence"][0]
  if e.get("evidence_sufficiency")!="insufficient" or e.get("query")==t.get("payload",{}).get("query"): errs.append(f"line {i}: refinement mismatch")
 if c=="abstain_when_unsupported" and t.get("reason")!="insufficient_or_unverifiable_evidence": errs.append(f"line {i}: abstention mismatch")
if len(lines)!=N: errs.append(f"expected {N}, got {len(lines)}")
for c in cats:
 if counts[c]!=5020: errs.append(f"{c}: count mismatch")
 if len(fam[c])<50: errs.append(f"{c}: insufficient scenario families")
man=json.loads(m.read_text()); digest=hashlib.sha256(raw).hexdigest()
if man.get("record_count")!=N or man.get("sha256_jsonl")!=digest: errs.append("manifest count/hash mismatch")
if man.get("held_out_evaluation_records_included")!=0 or man.get("held_out_records_excluded")!=101: errs.append("evaluation exclusion mismatch")
report={"records":len(lines),"unique_ids":len(ids),"unique_states":len(states),"category_counts":dict(counts),"scenario_families":{k:len(v) for k,v in fam.items()},"sha256":digest,"errors":errs,"passed":not errs,"human_expert_reviewed":False,"limitation":"Automated consistency checks do not replace expert semantic review."}
Path("celm-retrieval-decision-making-v4-validation.json").write_text(json.dumps(report,indent=2)+"\n"); print(json.dumps(report,indent=2)); sys.exit(0 if not errs else 1)
