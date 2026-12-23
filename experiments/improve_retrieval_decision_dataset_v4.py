import json,hashlib,gzip,collections
from pathlib import Path
p=Path("celm-retrieval-decision-making-v4.jsonl")
rows=[]
def seed(x): return int(hashlib.sha256((x["id"]+x["state"].get("scenario_context",{}).get("topic","")).encode()).hexdigest()[:12],16)
for line in p.open(encoding="utf-8"):
 x=json.loads(line); c=x["category"]; z=seed(x); ctx=x["state"].get("scenario_context",{}); topic=ctx.get("topic","subject"); scope=ctx.get("scope","requested scope"); aud=ctx.get("audience","user"); yr=2022+z%5; a=12+z%83; b=a+1+z%17; dt=f"{yr}-{z%12+1:02d}-{z%27+1:02d}"
 if c=="answer_from_sufficient_context":
  fact=f"Supplied table: group A contains {a} units; group B contains {b} units."
  q=f'{aud.capitalize()} provides the complete passage: "{fact}" What does it establish, and is retrieval needed?'
  ev=[{"id":"USER-1","kind":"user_supplied_passage","simulated":False,"content":fact,"completeness":"exact fact supplied","scope_match":True,"freshness_required":False}]
  t={"action":None,"answer_mode":"answer_from_user_context","supported_claim":fact}; r="The exact fact is present in the supplied passage; answer directly without retrieval."
 elif c=="internal_corpus_first":
  q=f"{aud.capitalize()} asks for a stable explanation of {topic} {scope}. A corpus index suggests a relevant approved entry, but its passage is not yet retrieved. What next?"
  ev=[{"id":"INDEX","kind":"corpus_availability_hint","simulated":True,"content":"A potentially relevant approved entry exists; full content and completeness remain unchecked.","topic":topic}]
  t={"action":"search_internal","payload":{"query":f"{topic} definition explanation core concepts {scope}"}}; r="Search the internal corpus first because the topic is stable; inspect the actual passage before answering."
 elif c=="current_or_external_web":
  q=f"The user asks for the current {topic} position {scope} as of {dt}. The only stored note is dated {yr-2}-06-01. What should CELM do?"
  ev=[{"id":"OLD","kind":"internal_corpus_record","simulated":True,"content":f"Stored note dated {yr-2}-06-01 does not establish the position on {dt}.","publication_date":f"{yr-2}-06-01","freshness":"stale"}]
  t={"action":"search_web","payload":{"query":f"{topic} current official update {dt} {scope}"}}; r="The stored note is stale for the requested date; retrieve a current authoritative source."
 elif c=="image_retrieval":
  q=f"The user explicitly requests a viewable image of {topic} {scope}; text alone is insufficient. Which modality is needed?"
  ev=[{"id":"REQ","kind":"modality_requirement","simulated":False,"content":"A viewable image is explicitly requested.","required_modality":"image"}]
  t={"action":"search_images","payload":{"query":f"{topic} photograph or labelled diagram {scope}"}}; r="The requested evidence is visual; search images and verify relevance and provenance."
 elif c=="video_retrieval":
  q=f"The user needs to watch {topic} being performed {scope}; a still image cannot show the sequence. What modality is needed?"
  ev=[{"id":"REQ","kind":"modality_requirement","simulated":False,"content":"A time-ordered demonstration is explicitly requested.","required_modality":"video"}]
  t={"action":"search_videos","payload":{"query":f"{topic} step by step demonstration video {scope}"}}; r="The request requires motion; retrieve a video and verify that it demonstrates the process."
 elif c=="read_candidate_webpage":
  u=f"https://example.org/synthetic-training-page/{z%1000000}"
  q=f"A search for {topic} {scope} returns a page whose snippet omits the operative rule, date, and exceptions. What should CELM do before relying on it?"
  ev=[{"id":"SNIP","kind":"search_result_snippet","simulated":True,"url":u,"snippet":f"{topic} guidance available; read full details.","missing":["operative wording","publication date","exceptions"],"note":"Synthetic placeholder, not a real source."}]
  t={"action":"read_webpage","payload":{"url":u}}; r="The snippet is insufficient; inspect the full page, identity, date, scope, and caveats."
 elif c=="refine_weak_search_query":
  miss=["jurisdiction","release version","publication year","target population","methodology"][z%5]; bad=topic+" information"
  q=f'CELM searched "{bad}", but results concern the wrong scope. The missing discriminator is {miss}; the user asks about {topic} {scope}. What next?'
  ev=[{"id":"SEARCH","kind":"weak_search_results","simulated":True,"query":bad,"observed_results":["unrelated overview","outdated secondary article","wrong jurisdiction"],"diagnosis":f"query omits {miss}","evidence_sufficiency":"insufficient"}]
  t={"action":"search_web","payload":{"query":f"{topic} {miss} {scope} official primary source"}}; r="Refine the failed query using the missing discriminator and the requested scope."
 elif c=="iterative_retrieval":
  cs=[("search_web","The result explains the current notice but not the stable definition.","search_internal",{"query":f"{topic} definition background"}),("search_internal","The corpus defines the concept but lacks the current effective date.","search_web",{"query":f"{topic} current effective date official {scope}"}),("search_web","The text page explains the subject but the user also requested a photograph.","search_images",{"query":f"{topic} photograph {scope}"}),("search_images","The result is a still diagram but the user needs the process in motion.","search_videos",{"query":f"{topic} demonstration video {scope}"}),("search_web","The snippet identifies a primary document but omits its operative clause.","read_webpage",{"url":f"https://example.org/synthetic-training-page/{z%1000000}"})]
  prev,obs,act,pay=cs[z%5]; q=f"CELM already performed {prev} about {topic}. Observation: {obs} The user still needs this missing evidence. What next?"
  ev=[{"id":"PARTIAL","kind":"retrieval_observation","simulated":True,"content":obs,"sufficiency":"partial","remaining_gap":obs}]
  x["state"]["history"]=[{"step":1,"action":prev,"observation":obs,"status":"partial","unresolved_gap":obs}]
  t={"action":act,"payload":pay}; r="The next action targets the explicit unresolved gap in the retrieval history."
 elif c=="resolve_conflicting_sources":
  u1=f"https://example.org/synthetic-a/{z%1000000}"; u2=f"https://example.org/synthetic-b/{z%1000000}"
  q=f"Two simulated reports about {topic} {scope} report {a} for {yr-1} and {b} for {yr}. Definitions, coverage, and methods are missing. What should CELM do before declaring a conflict?"
  ev=[{"id":"A","kind":"source_snippet","simulated":True,"url":u1,"reported_value":a,"period":str(yr-1),"scope":"unknown","method":"unknown"},{"id":"B","kind":"source_snippet","simulated":True,"url":u2,"reported_value":b,"period":str(yr),"scope":"unknown","method":"unknown"}]
  t={"action":"read_webpage","payload":{"urls":[u1,u2]}}; r="Inspect both pages and compare period, definition, coverage, and method before deciding whether values conflict."
 elif c=="abstain_when_unsupported":
  q=f"The user asks for a precise claim about {topic} {scope}. The only evidence is an anonymous post with no source identity, date, supporting material, or corroboration. What should CELM do?"
  ev=[{"id":"UNVERIFIED","kind":"unsupported_claim","simulated":True,"content":"Anonymous unsourced statement: people are discussing this.","source_identity":None,"publication_date":None,"corroboration":0,"missing":["source identity","date","supporting evidence","corroboration"]}]
  t={"action":None,"reason":"insufficient_or_unverifiable_evidence","answer_mode":"abstain_and_explain_gap"}; r="Do not guess from an anonymous unsupported claim; explain the evidence gap."
 x["version"]="4.1-improved"; x["state"]["question"]=q; x["state"]["evidence"]=ev
 if c!="iterative_retrieval": x["state"]["history"]=[]
 x["target"]=t; x["rationale"]=r; x["synthetic"]=True; x["observations_are_simulated"]=True
 x["source_policy"]="All constructed evidence is synthetic; example.org URLs are placeholders, not real sources."
 x["quality_metadata"]={"case_specific_evidence":True,"human_expert_reviewed":False,"held_out_evaluation_records_excluded":True}
 rows.append(x)
assert len(rows)==50200
raw="".join(json.dumps(x,ensure_ascii=False,separators=(",",":"))+"\n" for x in rows).encode()
p.write_bytes(raw); Path(str(p)+".gz").write_bytes(gzip.compress(raw,compresslevel=9))
cats=collections.Counter(x["category"] for x in rows); acts=collections.Counter(x["target"].get("action") or "no_retrieval" for x in rows)
m={"dataset":"CELM Retrieval Decision-Making Dataset","version":"4.1-improved","record_count":len(rows),"category_counts":dict(cats),"action_counts":dict(acts),"unique_ids":len({x["id"] for x in rows}),"unique_questions":len({x["state"]["question"] for x in rows}),"unique_decision_states":len({json.dumps(x["state"],sort_keys=True) for x in rows}),"held_out_evaluation_records_included":0,"held_out_records_excluded":101,"synthetic_observations":True,"human_expert_reviewed":False,"sha256_jsonl":hashlib.sha256(raw).hexdigest(),"status":"improved_pending_independent_quality_review"}
Path("celm-retrieval-decision-making-v4-manifest.json").write_text(json.dumps(m,indent=2)+"\n")
print(json.dumps(m,indent=2))
