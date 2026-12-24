#!/usr/bin/env python3
"""Strict structural and task-semantic validation for CELM Internet Retrieval Competence Dataset v1.3."""
from __future__ import annotations
import collections, hashlib, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"celm-internet-retrieval-competence-v1.jsonl"
MANIFEST=ROOT/"celm-internet-retrieval-competence-v1-manifest.json"
LIVE=ROOT/"celm-internet-retrieval-live-probes.json"
REPORT=ROOT/"celm-internet-retrieval-competence-v1-validation.json"
EXPECTED=50200
PER=5020
CATS={"web_search_execution":"search_web","search_result_interpretation":"interpret_search_results",
"webpage_reading":"read_webpage","image_retrieval":"search_images","video_retrieval":"search_videos",
"query_refinement":"search_web","multi_step_retrieval":"multi_step_retrieval",
"evidence_extraction_synthesis":"extract_and_synthesize","source_validation_citation":"validate_source",
"retrieval_failure_recovery":"recover_retrieval"}
REQUIRED={
"web_search_execution":{"results","source_urls","limitations"},
"search_result_interpretation":{"selected_result","selection_reason","rejected_results","missing_evidence"},
"webpage_reading":{"page_title","relevant_passage","source_url","publication_date_or_unknown","limitations"},
"image_retrieval":{"image_url","image_source","caption_or_description","attribution"},
"video_retrieval":{"video_url","platform","title","publisher_or_creator"},
"query_refinement":{"refined_query","constraints_added","reason_for_refinement"},
"multi_step_retrieval":{"action_sequence","retrieval_history","evidence_chain","limitations"},
"evidence_extraction_synthesis":{"claim","evidence","source_url","limitations"},
"source_validation_citation":{"url_verdict","publisher","date","scope","claim_support","citation"},
"retrieval_failure_recovery":{"failure_status","recovery_attempts","final_status","limitations"}}
errors=[]
def fail(msg):
    if len(errors)<500: errors.append(msg)
if not all(p.is_file() for p in (DATA,MANIFEST,LIVE)): raise SystemExit("Required dataset/manifest/live probes missing.")
raw=DATA.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
manifest=json.loads(MANIFEST.read_text(encoding="utf-8"))
live_raw=LIVE.read_bytes(); live=json.loads(live_raw.decode("utf-8")); probes=live.get("probes",[])
if hashlib.sha256(live_raw).hexdigest()!=manifest.get("live_probe_file_sha256"): fail("Live probe hash mismatch.")
if live.get("database_writes_performed") is not False or live.get("training_performed") is not False: fail("Live probe capture was not read-only.")
if manifest.get("sha256_jsonl")!=digest: fail("Dataset SHA-256 mismatch.")
if manifest.get("version")!="1.3" or manifest.get("record_count")!=EXPECTED or manifest.get("target_records")!=EXPECTED: fail("Manifest version/count mismatch.")
if manifest.get("held_out_evaluation_records_included")!=0 or manifest.get("held_out_records_excluded")!=101: fail("Held-out evaluation exclusion mismatch.")
if manifest.get("human_expert_reviewed") is not False: fail("Human review disclosure incorrect.")
probe_map={p.get("probe_id"):p for p in probes}
ids=set(); questions=set(); states=set(); counts=collections.Counter(); families=collections.defaultdict(set)
live_refs=collections.Counter(); source_modes=collections.Counter()
lines=raw.decode("utf-8").splitlines()
for n,line in enumerate(lines,1):
 try: r=json.loads(line)
 except Exception: fail(f"line {n}: invalid JSON"); continue
 if r.get("version")!="1.3" or r.get("dataset")!="CELM Internet Retrieval Competence Dataset": fail(f"line {n}: wrong dataset/version")
 rid=r.get("id")
 if not rid or rid in ids: fail(f"line {n}: missing/duplicate ID")
 ids.add(rid)
 cat=r.get("category")
 if cat not in CATS: fail(f"line {n}: unknown category"); continue
 counts[cat]+=1
 s=r.get("state") or {}; t=r.get("target") or {}; ctx=s.get("retrieval_context") or {}; payload=t.get("payload") or {}
 q=s.get("question")
 if not isinstance(q,str) or len(q)<35: fail(f"line {n}: missing/short question")
 if q in questions: fail(f"line {n}: duplicate question")
 questions.add(q)
 state_text=json.dumps(s,sort_keys=True,ensure_ascii=False)
 if state_text in states: fail(f"line {n}: duplicate state")
 states.add(state_text); families[cat].add(s.get("scenario_family"))
 if t.get("action")!=CATS[cat] or payload.get("action")!=CATS[cat]: fail(f"line {n}: category/action/payload mismatch")
 if t.get("must_not_invent_results") is not True: fail(f"line {n}: no-fabrication guard missing")
 if not REQUIRED[cat].issubset(set(t.get("required_output",[]))): fail(f"line {n}: required outputs incomplete")
 if r.get("quality_metadata",{}).get("held_out_evaluation_records_excluded") is not True: fail(f"line {n}: held-out exclusion marker missing")
 if r.get("quality_metadata",{}).get("human_expert_reviewed") is not False: fail(f"line {n}: false expert-review claim")
 if cat=="query_refinement":
  initial=ctx.get("initial_query"); refined=payload.get("refined_query")
  if not initial or not refined or initial==refined or initial not in q or refined not in json.dumps(payload): fail(f"line {n}: query refinement lacks distinct initial/refined query")
  if ctx.get("context") not in ("the initial query is too broad and needs an explicit scope","the initial query lacks an authoritative-source constraint","the initial query lacks a publication-date constraint"): fail(f"line {n}: irrelevant query-refinement context")
  if set(payload.get("constraints_added",[]))!={"scope","official_primary_source","publication_date"}: fail(f"line {n}: refinement constraints inaccurate or incomplete")
  ev=payload.get("constraint_evidence",{})
  if ev.get("scope")!=s.get("scope") or ev.get("official_primary_source") not in refined.lower() or ev.get("publication_date") not in refined.lower(): fail(f"line {n}: refinement constraint evidence does not match query")
 if cat=="multi_step_retrieval":
  steps=payload.get("steps",[])
  acts=[x.get("action") for x in steps if isinstance(x,dict)]
  if len(steps)<4 or acts!=["search_web","interpret_search_results","read_webpage","extract_and_synthesize"]: fail(f"line {n}: multi-step sequence incomplete or misordered")
  if not isinstance(ctx.get("prior_steps"),list) or len(ctx.get("prior_steps",[]))!=3 or not isinstance(ctx.get("retrieval_history"),list) or len(ctx.get("retrieval_history",[]))!=3: fail(f"line {n}: multi-step prior-state/history must contain the three completed steps")
  if not ctx.get("synthetic_trace_outputs_supplied") or ctx.get("action_sequence")!=acts: fail(f"line {n}: multi-step outputs/action sequence missing or inconsistent")
  if [x.get("step") for x in ctx.get("prior_steps",[])]!=[1,2,3] or [x.get("step") for x in ctx.get("retrieval_history",[])]!=[1,2,3]: fail(f"line {n}: prior steps/history do not represent completed steps 1-3")
  for ix,step in enumerate(steps):
   if not isinstance(step.get("simulated_output"),dict): fail(f"line {n}: step {ix+1} has no explicit output")
   if ix>0 and not any(str(v).startswith(f"step_{ix}.") for v in step.get("input",{}).values()): fail(f"line {n}: step {ix+1} does not consume preceding output")
   if "<" in json.dumps(step) or ">" in json.dumps(step): fail(f"line {n}: unresolved placeholder dependency")
 if cat=="search_result_interpretation":
  candidates=ctx.get("candidate_results",[])
  if len(candidates)<3 or len({x.get("id") for x in candidates})<3 or not ctx.get("candidate_data_is_synthetic"): fail(f"line {n}: candidate result set missing/unclear")
 if cat=="evidence_extraction_synthesis":
  hist=ctx.get("retrieval_history",[])
  if not hist or not hist[0].get("source",{}).get("content") or not ctx.get("source_content_is_synthetic"): fail(f"line {n}: source evidence input missing or provenance unclear")
 if cat=="source_validation_citation":
  src=ctx.get("candidate_source",{})
  if not src.get("url") or not src.get("publisher") or not src.get("page_text") or not ctx.get("candidate_is_synthetic"): fail(f"line {n}: source validation candidate incomplete")
  if ".example.invalid" not in src.get("url","") or src.get("publisher")!="Unverified publisher" or src.get("date")!="unknown": fail(f"line {n}: source-validation synthetic uncertainty must be explicit")
 if cat=="retrieval_failure_recovery":
  if not ctx.get("failed_attempt",{}).get("failure") or not t.get("failure_handling"): fail(f"line {n}: failure state or policy missing")
 if cat in ("web_search_execution","image_retrieval","video_retrieval","webpage_reading"):
  if cat=="webpage_reading" and not payload.get("url"): fail(f"line {n}: webpage URL missing")
  if cat!="webpage_reading" and not payload.get("query"): fail(f"line {n}: retrieval query missing")
 prov=r.get("provenance") or {}; is_live=prov.get("live_service_observation") is True
 source_modes[s.get("source_mode")]+=1
 if is_live:
  ref=prov.get("live_probe_id"); p=probe_map.get(ref)
  if not p or s.get("live_probe_id")!=ref or prov.get("synthetic_observation") is not False: fail(f"line {n}: live provenance mismatch")
  else:
   response=p.get("response",{}); data=response.get("data",{})
   if not response.get("transport_ok") or not isinstance(data,dict) or data.get("success") is not True: fail(f"line {n}: linked live probe unsuccessful")
   if p.get("action")!=payload.get("action"): fail(f"line {n}: live probe action mismatch")
   if p.get("action")=="read_webpage":
    if p.get("url")!=payload.get("url") or p.get("url") not in q or "summarize the page's actual content" not in q.lower(): fail(f"line {n}: live webpage question/URL/content-task mismatch")
   else:
    if p.get("query")!=payload.get("query") or p.get("query") not in q: fail(f"line {n}: live search question/query mismatch")
  live_refs[ref]+=1
 else:
  if prov.get("synthetic_observation") is not True or prov.get("live_probe_id") is not None or s.get("source_mode")!="synthetic_training_scenario": fail(f"line {n}: synthetic provenance mismatch")
  if not ctx.get("scenario_is_synthetic") and cat not in ("search_result_interpretation","evidence_extraction_synthesis","source_validation_citation","retrieval_failure_recovery","query_refinement","multi_step_retrieval"): fail(f"line {n}: synthetic scenario label missing")
for cat in CATS:
 if counts[cat]!=PER: fail(f"{cat}: expected {PER}, got {counts[cat]}")
 if len(families[cat])<100: fail(f"{cat}: fewer than 100 distinct scenario families")
for ref,num in live_refs.items():
 if num!=1: fail(f"live probe {ref} claimed by {num} records")
if len(lines)!=EXPECTED or len(ids)!=EXPECTED or len(questions)!=EXPECTED or len(states)!=EXPECTED: fail("Total/unique count mismatch.")
if manifest.get("category_counts")!={k:PER for k in CATS}: fail("Manifest category counts mismatch.")
report={"dataset":"CELM Internet Retrieval Competence Dataset v1.3","records":len(lines),
 "unique_ids":len(ids),"unique_questions":len(questions),"unique_states":len(states),
 "category_counts":dict(counts),"scenario_families":{k:len(v) for k,v in families.items()},
 "source_modes":dict(source_modes),"live_probe_references":len(live_refs),
 "sha256_jsonl":digest,"held_out_evaluation_records_included":0,"held_out_records_excluded":101,
 "human_expert_reviewed":False,"errors":errors,"passed":not errors,
 "limitations":["Synthetic examples are generated scenarios, not observed user sessions.",
 "Only records linked to a unique matching probe contain actual gateway observations.",
 "Automated semantic checks do not establish factual truth or human expert review."]}
REPORT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
print(json.dumps(report,indent=2))
sys.exit(0 if not errors else 1)
