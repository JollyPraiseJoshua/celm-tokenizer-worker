#!/usr/bin/env python3
"""Independent automated validation for CELM Internet Retrieval Competence Dataset v1.0."""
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
CATEGORIES={
"web_search_execution":{"search_web"},
"search_result_interpretation":{"interpret_search_results"},
"webpage_reading":{"read_webpage"},
"image_retrieval":{"search_images"},
"video_retrieval":{"search_videos"},
"query_refinement":{"search_web"},
"multi_step_retrieval":{"multi_step_retrieval","search_web","search_images","search_videos","read_webpage"},
"evidence_extraction_synthesis":{"extract_and_synthesize"},
"source_validation_citation":{"validate_source"},
"retrieval_failure_recovery":{"recover_retrieval"},
}
errors=[]
if not DATA.is_file() or not MANIFEST.is_file() or not LIVE.is_file():
    raise SystemExit("Required dataset, manifest, or live-probe file is missing.")
raw=DATA.read_bytes()
digest=hashlib.sha256(raw).hexdigest()
manifest=json.loads(MANIFEST.read_text(encoding="utf-8"))
live_raw=LIVE.read_bytes()
live=json.loads(live_raw.decode("utf-8"))
if hashlib.sha256(live_raw).hexdigest()!=manifest.get("live_probe_file_sha256"):
    errors.append("Live probe file hash does not match the manifest.")
if live.get("database_writes_performed") is not False or live.get("training_performed") is not False:
    errors.append("Live probe run must be read-only and evaluation-only.")
if manifest.get("sha256_jsonl")!=digest: errors.append("Dataset SHA-256 mismatch.")
if manifest.get("record_count")!=EXPECTED or manifest.get("target_records")!=EXPECTED:
    errors.append("Manifest record count is not 50,200.")
if manifest.get("held_out_evaluation_records_included")!=0 or manifest.get("held_out_records_excluded")!=101:
    errors.append("Held-out evaluation exclusion metadata is incorrect.")
if manifest.get("human_expert_reviewed") is not False:
    errors.append("Human expert review metadata must accurately be false.")
probes=live.get("probes",[])
probe_ids={p.get("probe_id") for p in probes}
probe_action_counts=collections.Counter(p.get("action") for p in probes)
for action in ("search_web","search_images","search_videos","read_webpage"):
    if probe_action_counts[action]<1: errors.append(f"No live gateway probe for {action}.")
ids=set(); questions=set(); states=set(); counts=collections.Counter()
families=collections.defaultdict(set)
source_modes=collections.Counter()
live_refs=collections.Counter()
lines=raw.decode("utf-8").splitlines()
for line_no,line in enumerate(lines,1):
    try: record=json.loads(line)
    except Exception:
        errors.append(f"Line {line_no}: invalid JSON"); continue
    rid=record.get("id")
    if not rid or rid in ids: errors.append(f"Line {line_no}: missing/duplicate ID")
    ids.add(rid)
    if record.get("dataset")!="CELM Internet Retrieval Competence Dataset" or record.get("version")!="1.0":
        errors.append(f"Line {line_no}: incorrect dataset/version")
    cat=record.get("category"); counts[cat]+=1
    if cat not in CATEGORIES:
        errors.append(f"Line {line_no}: unknown category"); continue
    state=record.get("state") or {}; target=record.get("target") or {}
    question=state.get("question")
    if not isinstance(question,str) or len(question.strip())<20:
        errors.append(f"Line {line_no}: missing or too-short question")
    elif question in questions: errors.append(f"Line {line_no}: duplicate question")
    questions.add(question)
    st=json.dumps(state,sort_keys=True,ensure_ascii=False)
    if st in states: errors.append(f"Line {line_no}: duplicate state")
    states.add(st)
    families[cat].add(state.get("scenario_family"))
    if target.get("action") not in CATEGORIES[cat]:
        errors.append(f"Line {line_no}: category/action mismatch")
    payload=(target.get("payload") or {})
    if cat in {"source_validation_citation","retrieval_failure_recovery"} and target.get("action") != payload.get("action"):
        errors.append(f"Line {line_no}: target action does not match executable payload action")
    if target.get("must_not_invent_results") is not True:
        errors.append(f"Line {line_no}: missing no-fabrication requirement")
    if record.get("quality_metadata",{}).get("held_out_evaluation_records_excluded") is not True:
        errors.append(f"Line {line_no}: missing held-out exclusion marker")
    if record.get("quality_metadata",{}).get("human_expert_reviewed") is not False:
        errors.append(f"Line {line_no}: expert-review disclosure incorrect")
    prov=record.get("provenance") or {}
    mode=state.get("source_mode")
    source_modes[mode]+=1
    is_live=prov.get("live_service_observation") is True
    if is_live:
        ref=prov.get("live_probe_id")
        if not ref or ref not in probe_ids: errors.append(f"Line {line_no}: live probe reference missing")
        if state.get("live_probe_id")!=ref: errors.append(f"Line {line_no}: live probe IDs disagree")
        live_refs[ref]+=1
        if prov.get("synthetic_observation") is not False: errors.append(f"Line {line_no}: live record marked synthetic")
    else:
        if prov.get("synthetic_observation") is not True or mode!="synthetic_training_scenario":
            errors.append(f"Line {line_no}: synthetic provenance is not explicit")
        if prov.get("live_probe_id") is not None: errors.append(f"Line {line_no}: synthetic record contains live probe ID")
    if cat=="image_retrieval" and not {"image_url","image_source","attribution"}.issubset(set(target.get("required_output",[]))):
        errors.append(f"Line {line_no}: image outputs incomplete")
    if cat=="video_retrieval" and not {"video_url","platform","publisher_or_creator"}.issubset(set(target.get("required_output",[]))):
        errors.append(f"Line {line_no}: video outputs incomplete")
    if cat=="retrieval_failure_recovery" and not target.get("failure_handling"):
        errors.append(f"Line {line_no}: failure recovery policy missing")
for cat in CATEGORIES:
    if counts[cat]!=PER: errors.append(f"{cat}: expected 5,020 records, got {counts[cat]}")
    if len(families[cat])<30: errors.append(f"{cat}: insufficient scenario family diversity ({len(families[cat])})")
for ref,n in live_refs.items():
    if n!=1: errors.append(f"Live probe {ref} was reused by {n} records; only one record may claim a live observation.")
if len(lines)!=EXPECTED: errors.append(f"Expected 50,200 lines, found {len(lines)}.")
if len(ids)!=EXPECTED: errors.append(f"Expected 50,200 unique IDs, found {len(ids)}.")
if len(questions)!=EXPECTED: errors.append(f"Expected 50,200 unique questions, found {len(questions)}.")
if len(states)!=EXPECTED: errors.append(f"Expected 50,200 unique states, found {len(states)}.")
if manifest.get("category_counts")!={k:PER for k in CATEGORIES}: errors.append("Manifest category counts mismatch.")
report={
"dataset":"CELM Internet Retrieval Competence Dataset v1.0",
"records":len(lines),"unique_ids":len(ids),"unique_questions":len(questions),"unique_states":len(states),
"category_counts":dict(counts),"scenario_families":{k:len(v) for k,v in families.items()},
"source_modes":dict(source_modes),"live_probe_references":len(live_refs),
"live_probe_action_counts":dict(probe_action_counts),"sha256_jsonl":digest,
"held_out_evaluation_records_included":0,"held_out_records_excluded":101,
"human_expert_reviewed":False,"errors":errors,"passed":not errors,
"limitations":["Most records are generated training scenarios, not observed user sessions.",
"Only records explicitly linked to a unique live probe contain actual gateway observations.",
"Automated structural and consistency checks do not establish factual correctness or expert review."]
}
REPORT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
print(json.dumps(report,indent=2))
sys.exit(0 if not errors else 1)
