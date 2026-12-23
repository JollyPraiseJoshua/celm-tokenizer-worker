#!/usr/bin/env python3
import collections, gzip, hashlib, json, re, sys
from pathlib import Path

P=Path("celm-retrieval-decision-making-v3.jsonl")
M=Path("celm-retrieval-decision-making-v3-manifest.json")
EXPECTED=50200
CATS={"answer_from_sufficient_context","internal_corpus_first","current_or_external_web","image_retrieval","video_retrieval","read_candidate_webpage","refine_weak_search_query","iterative_retrieval","resolve_conflicting_sources","abstain_when_unsupported"}
ACTIONS={None,"search_internal","search_web","search_images","search_videos","read_webpage"}
errors=[]; counts=collections.Counter(); families=collections.defaultdict(set); rationale=collections.defaultdict(set); ids=set(); states=set(); action_counts=collections.Counter()
if not P.is_file() or not M.is_file(): raise SystemExit("Dataset or manifest missing")
raw=P.read_bytes()
try: lines=raw.decode("utf-8").splitlines()
except UnicodeDecodeError: raise SystemExit("Dataset is not UTF-8")
for n,line in enumerate(lines,1):
    try: x=json.loads(line)
    except Exception as e: errors.append(f"line {n}: invalid JSON: {e}"); continue
    required={"id","dataset","version","category","scenario_family","state","target","rationale","synthetic","observations_are_simulated","source_policy"}
    if not required.issubset(x): errors.append(f"line {n}: missing required keys")
    if x.get("id") in ids: errors.append(f"line {n}: duplicate ID")
    ids.add(x.get("id"))
    cat=x.get("category"); counts[cat]+=1
    if cat not in CATS: errors.append(f"line {n}: unknown category")
    families[cat].add(x.get("scenario_family"))
    rationale[cat].add(x.get("rationale"))
    if x.get("synthetic") is not True or x.get("observations_are_simulated") is not True: errors.append(f"line {n}: simulation disclosure missing")
    if x.get("state",{}).get("constraints",{}).get("held_out_evaluation_records_excluded") is not True: errors.append(f"line {n}: eval exclusion constraint missing")
    state=json.dumps(x.get("state"),sort_keys=True,ensure_ascii=False)
    if state in states: errors.append(f"line {n}: duplicate decision state")
    states.add(state)
    target=x.get("target",{}); action=target.get("action")
    action_counts[action or "no_retrieval"]+=1
    if action not in ACTIONS: errors.append(f"line {n}: unsupported action {action}")
    expected={
      "answer_from_sufficient_context":{None},"internal_corpus_first":{"search_internal"},
      "current_or_external_web":{"search_web"},"image_retrieval":{"search_images"},
      "video_retrieval":{"search_videos"},"read_candidate_webpage":{"read_webpage"},
      "refine_weak_search_query":{"search_web"},"iterative_retrieval":{"search_internal","search_web","search_images","search_videos","read_webpage"},
      "resolve_conflicting_sources":{"read_webpage"},"abstain_when_unsupported":{None}
    }.get(cat,{"INVALID"})
    if action not in expected: errors.append(f"line {n}: category/action mismatch")
    if action and not isinstance(target.get("payload"),dict): errors.append(f"line {n}: retrieval payload missing")
    if action=="search_internal" and not target["payload"].get("query"): errors.append(f"line {n}: empty internal query")
    if action in {"search_web","search_images","search_videos"} and not target["payload"].get("query"): errors.append(f"line {n}: empty search query")
    if action=="read_webpage":
      url=target["payload"].get("url","")
      if not re.match(r"^https://[A-Za-z0-9.-]+/",url): errors.append(f"line {n}: invalid candidate URL")
      if not any(e.get("kind")=="candidate_url" and e.get("simulated") is True for e in x.get("state",{}).get("evidence",[])): errors.append(f"line {n}: simulated candidate URL not disclosed")
    if cat=="answer_from_sufficient_context" and not x["state"].get("evidence"): errors.append(f"line {n}: missing supplied evidence")
    if cat=="abstain_when_unsupported" and target.get("reason")!="insufficient_or_unverifiable_evidence": errors.append(f"line {n}: abstention reason missing")
    q=x.get("state",{}).get("question","")
    if len(q)<65: errors.append(f"line {n}: question too short")
    if re.search(r"example\\.org|lorem ipsum|TODO|INSERT HERE|PLACEHOLDER",json.dumps(x),re.I): errors.append(f"line {n}: placeholder/fake domain")
if len(lines)!=EXPECTED: errors.append(f"wrong total count: {len(lines)}")
for c in CATS:
    if counts[c]!=5020: errors.append(f"{c}: expected 5020 got {counts[c]}")
    if len(families[c])<8: errors.append(f"{c}: inadequate scenario-family diversity ({len(families[c])})")
    if len(rationale[c])<3: errors.append(f"{c}: inadequate rationale diversity")
try: manifest=json.loads(M.read_text())
except Exception as e: errors.append(f"manifest invalid: {e}"); manifest={}
digest=hashlib.sha256(raw).hexdigest()
if manifest.get("record_count")!=EXPECTED: errors.append("manifest count mismatch")
if manifest.get("sha256_jsonl")!=digest: errors.append("manifest SHA-256 mismatch")
if manifest.get("held_out_records_excluded")!=101: errors.append("manifest does not record exclusion of 101 eval records")
if manifest.get("held_out_evaluation_records_included")!=0: errors.append("manifest indicates held-out records included")
if manifest.get("unique_decision_states")!=len(states): errors.append("manifest unique-state count mismatch")
report={"records":len(lines),"unique_ids":len(ids),"unique_decision_states":len(states),"category_counts":dict(counts),"action_counts":dict(action_counts),"scenario_families_per_category":{k:len(v) for k,v in families.items()},"rationale_variants_per_category":{k:len(v) for k,v in rationale.items()},"sha256_jsonl":digest,"errors":errors,"passed":not errors,"note":"This verifies structure, variety indicators and label consistency; it does not prove semantic correctness of every synthetic example."}
Path("celm-retrieval-decision-making-v3-validation.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
if errors: sys.exit(1)
