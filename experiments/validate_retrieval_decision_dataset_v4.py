#!/usr/bin/env python3
"""Strict structural and label-consistency checks for CELM RDM v4."""
import collections, hashlib, json, re, sys
from pathlib import Path
P=Path("celm-retrieval-decision-making-v4.jsonl"); M=Path("celm-retrieval-decision-making-v4-manifest.json")
N=50200
CATS={"answer_from_sufficient_context","internal_corpus_first","current_or_external_web","image_retrieval","video_retrieval","read_candidate_webpage","refine_weak_search_query","iterative_retrieval","resolve_conflicting_sources","abstain_when_unsupported"}
EXPECTED={"answer_from_sufficient_context":{None},"internal_corpus_first":{"search_internal"},"current_or_external_web":{"search_web"},"image_retrieval":{"search_images"},"video_retrieval":{"search_videos"},"read_candidate_webpage":{"read_webpage"},"refine_weak_search_query":{"search_web"},"iterative_retrieval":{"search_internal","search_web","search_images","search_videos","read_webpage"},"resolve_conflicting_sources":{"read_webpage"},"abstain_when_unsupported":{None}}
errors=[]; ids=set(); states=set(); counts=collections.Counter(); actions=collections.Counter(); questions=collections.Counter(); families=collections.defaultdict(set); rationale=collections.defaultdict(set)
if not P.exists() or not M.exists(): raise SystemExit("Missing dataset or manifest")
raw=P.read_bytes()
try: lines=raw.decode("utf-8").splitlines()
except UnicodeDecodeError: raise SystemExit("JSONL is not UTF-8")
for n,line in enumerate(lines,1):
 try: x=json.loads(line)
 except Exception as e: errors.append(f"line {n}: invalid JSON: {e}"); continue
 cat=x.get("category"); counts[cat]+=1
 if cat not in CATS: errors.append(f"line {n}: unknown category {cat}"); continue
 if x.get("id") in ids: errors.append(f"line {n}: duplicate id")
 ids.add(x.get("id"))
 st=x.get("state") or {}; target=x.get("target") or {}
 q=st.get("question",""); questions[q]+=1; families[cat].add(st.get("scenario_family")); rationale[cat].add(x.get("rationale"))
 if len(q)<100: errors.append(f"line {n}: question too short")
 if x.get("synthetic") is not True or x.get("observations_are_simulated") is not True: errors.append(f"line {n}: synthetic disclosure missing")
 if st.get("constraints",{}).get("held_out_evaluation_records_excluded") is not True: errors.append(f"line {n}: evaluation exclusion marker missing")
 state=json.dumps(st,sort_keys=True,ensure_ascii=False)
 if state in states: errors.append(f"line {n}: duplicate decision state")
 states.add(state)
 action=target.get("action"); actions[action or "no_retrieval"]+=1
 if action not in EXPECTED[cat]: errors.append(f"line {n}: category/action mismatch {cat}/{action}")
 if action:
  payload=target.get("payload")
  if not isinstance(payload,dict): errors.append(f"line {n}: action payload missing")
  elif action in {"search_internal","search_web","search_images","search_videos"} and len(payload.get("query","").split())<3: errors.append(f"line {n}: query too weak")
  elif action=="read_webpage":
   url=payload.get("url","")
   if not re.fullmatch(r"https://example\.org/simulated-source-\d+",url): errors.append(f"line {n}: candidate URL not clearly synthetic")
   if not any(e.get("kind")=="candidate_url" and e.get("simulated") is True for e in st.get("evidence",[])): errors.append(f"line {n}: candidate URL disclosure missing")
 if cat=="answer_from_sufficient_context":
  if not st.get("evidence") or st["evidence"][0].get("simulated") is not False or target.get("answer_mode")!="answer_from_user_context": errors.append(f"line {n}: direct-answer case lacks complete supplied evidence")
 if cat=="abstain_when_unsupported" and target.get("reason")!="insufficient_or_unverifiable_evidence": errors.append(f"line {n}: abstention reason missing")
 if cat=="iterative_retrieval" and not st.get("history"): errors.append(f"line {n}: iterative case lacks prior retrieval history")
 if cat=="resolve_conflicting_sources" and len(st.get("evidence",[]))<2: errors.append(f"line {n}: conflict case lacks two sources")
 if cat=="image_retrieval" and "image" not in (st.get("scenario_family","").lower()+" "+q.lower()): errors.append(f"line {n}: image intent not visible")
 if cat=="video_retrieval" and "video" not in (q.lower()+" "+st.get("scenario_family","").lower()) and "watch" not in q.lower() and "observe" not in q.lower(): errors.append(f"line {n}: video intent not visible")
if len(lines)!=N: errors.append(f"expected {N} rows, got {len(lines)}")
for c in CATS:
 if counts[c]!=5020: errors.append(f"{c}: expected 5020, got {counts[c]}")
 if len(families[c])<8: errors.append(f"{c}: fewer than 8 scenario families")
 if len(rationale[c])<1: errors.append(f"{c}: missing rationales")
try: manifest=json.loads(M.read_text())
except Exception as e: errors.append("manifest invalid: "+str(e)); manifest={}
digest=hashlib.sha256(raw).hexdigest()
if manifest.get("record_count")!=N: errors.append("manifest count mismatch")
if manifest.get("sha256_jsonl")!=digest: errors.append("manifest hash mismatch")
if manifest.get("unique_decision_states")!=len(states): errors.append("manifest unique-state mismatch")
if manifest.get("held_out_records_excluded")!=101 or manifest.get("held_out_evaluation_records_included")!=0: errors.append("held-out evaluation exclusion not recorded")
report={"records":len(lines),"unique_ids":len(ids),"unique_states":len(states),"unique_questions":len(questions),"category_counts":dict(counts),"action_counts":dict(actions),"scenario_families_per_category":{k:len(v) for k,v in families.items()},"max_exact_question_repeats":max(questions.values(),default=0),"sha256":digest,"errors":errors,"passed":not errors,"limitation":"Automated checks do not prove every synthetic decision is semantically correct; adversarial and human sample review remains necessary."}
Path("celm-retrieval-decision-making-v4-validation.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
sys.exit(0 if not errors else 1)
