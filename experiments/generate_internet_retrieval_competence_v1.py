#!/usr/bin/env python3
"""Generate corrected CELM Internet Retrieval Competence Dataset v1.3."""
from __future__ import annotations
import collections, hashlib, json, uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
LIVE=ROOT/"celm-internet-retrieval-live-probes.json"
OUT=ROOT/"celm-internet-retrieval-competence-v1.jsonl"
MANIFEST=ROOT/"celm-internet-retrieval-competence-v1-manifest.json"
TOTAL=50200
PER=5020
NS=uuid.UUID("f3f7f38c-2d1b-44cc-9b26-3f6d6a64e7b2")
CATS=[
"web_search_execution","search_result_interpretation","webpage_reading",
"image_retrieval","video_retrieval","query_refinement","multi_step_retrieval",
"evidence_extraction_synthesis","source_validation_citation","retrieval_failure_recovery"
]
TOPICS=[
"the latest official Python release","Uganda's published population estimates","Murchison Falls National Park",
"solar photovoltaic cell operation","PostgreSQL row-level security","WHO malaria guidance",
"the official OAuth 2.0 documentation","a public transport timetable","a river water-quality report",
"an archaeological site's dating method","a product safety recall","a NASA mission announcement",
"a laboratory centrifuge operating procedure","a constitutional amendment history","mobile phone specifications",
"a university admission deadline","a current climate assessment","a public event schedule",
"a software library end-of-life policy","African grey parrot identification","a leaking tap repair procedure",
"renewable energy documentary","the provenance of a historical photograph","passport renewal procedure",
"a public agency annual report","a scientific study sampling method","a vehicle maintenance interval",
"consumer appliance dimensions","a public museum opening schedule"
]
SCOPES=["Uganda","East Africa","the United Kingdom","the United States","the European Union",
"the latest published edition","the 2026 calendar year","the official issuing organisation",
"the named city","the currently supported software version"]
AUDIENCES=["a student","a software developer","a teacher","a researcher","a journalist",
"a public-service worker","a small-business owner","a technician","a policy analyst","a librarian"]
CONTEXTS_BY_CAT={
"web_search_execution":["the answer may have changed recently; prefer current primary sources","the requested geographic scope must be matched exactly","the user requires an official primary source","distinguish publication date from update date"],
"search_result_interpretation":["compare candidate authority, relevance, date, and scope","snippets are incomplete and cannot establish the full claim","reject results whose publisher or source identity is unclear"],
"webpage_reading":["the supplied page text may not contain the requested evidence","record page title and source URL separately from extracted claims","publication date may be absent and must be reported as unknown"],
"image_retrieval":["visual match and original source-page attribution are both required","distinguish image-file URL from the hosting page","reject duplicate or visually irrelevant image results"],
"video_retrieval":["confirm the result is a video page, not an ordinary article","record creator, platform, title, and watch URL","check whether the video demonstrates the requested subject"],
"query_refinement":["the initial query is too broad and needs an explicit scope","the initial query lacks an authoritative-source constraint","the initial query lacks a publication-date constraint"],
"multi_step_retrieval":["each retrieval step must consume the previous step output and preserve provenance","the evidence chain must connect the question to a selected source and extracted passage"],
"evidence_extraction_synthesis":["map each claim to supplied supporting text","separate directly supported facts from missing or inferred information"],
"source_validation_citation":["the candidate URL and publisher are deliberately unverified; do not treat them as real","check source identity, date, scope, and direct support before citing"],
"retrieval_failure_recovery":["a previous retrieval attempt failed; report each retry and its actual outcome","recover without inventing success or silently discarding the error"]
}
FAMILIES=["primary-source discovery","date-sensitive verification","geographic disambiguation",
"technical-documentation retrieval","visual-evidence discovery","video-demonstration retrieval",
"multi-source comparison","broken-link recovery","source attribution","snippet-to-page verification",
"evidence-gap completion","metadata extraction","duplicate-result rejection","scope matching",
"publisher identification","methodology inspection","citation validation","query reformulation",
"alternate-source discovery","direct-claim verification"]
ACTIONS={
"web_search_execution":"search_web","search_result_interpretation":"interpret_search_results",
"webpage_reading":"read_webpage","image_retrieval":"search_images","video_retrieval":"search_videos",
"query_refinement":"search_web","multi_step_retrieval":"multi_step_retrieval",
"evidence_extraction_synthesis":"extract_and_synthesize","source_validation_citation":"validate_source",
"retrieval_failure_recovery":"recover_retrieval"
}
REQUIRED={
"web_search_execution":["retrieval_status","results","source_urls","limitations"],
"search_result_interpretation":["selected_result","selection_reason","rejected_results","missing_evidence"],
"webpage_reading":["page_title","relevant_passage","source_url","publication_date_or_unknown","limitations"],
"image_retrieval":["image_url","image_source","caption_or_description","attribution"],
"video_retrieval":["video_url","platform","title","publisher_or_creator"],
"query_refinement":["refined_query","constraints_added","reason_for_refinement"],
"multi_step_retrieval":["action_sequence","retrieval_history","evidence_chain","limitations"],
"evidence_extraction_synthesis":["claim","evidence","source_url","limitations"],
"source_validation_citation":["url_verdict","publisher","date","scope","claim_support","citation"],
"retrieval_failure_recovery":["failure_status","recovery_attempts","final_status","limitations"]
}
def load_live():
    obj=json.loads(LIVE.read_text(encoding="utf-8"))
    probes=obj.get("probes",[])
    if len(probes)<10 or not all(p.get("response_provenance")=="live_gateway_http_response" for p in probes):
        raise RuntimeError("Live probe provenance/count check failed.")
    if obj.get("database_writes_performed") is not False or obj.get("training_performed") is not False:
        raise RuntimeError("Live probe capture must remain read-only.")
    return obj,probes
def probe_for(probes,cat,j):
    action={"web_search_execution":"search_web","image_retrieval":"search_images",
            "video_retrieval":"search_videos","webpage_reading":"read_webpage"}.get(cat)
    if action is None or j>=3: return None
    matches=[p for p in probes if p.get("action")==action]
    return matches[j] if j<len(matches) else None
def build(cat,j,probe):
    topic=TOPICS[(j*7+CATS.index(cat))%len(TOPICS)]
    scope=SCOPES[(j*3+CATS.index(cat))%len(SCOPES)]
    audience=AUDIENCES[(j*5+CATS.index(cat))%len(AUDIENCES)]
    context=CONTEXTS_BY_CAT[cat][j%len(CONTEXTS_BY_CAT[cat])]
    family=FAMILIES[(j*11+CATS.index(cat))%len(FAMILIES)]
    qid=f"IC11-{cat}-{j+1:05d}"
    query=f"{topic} — scope: {scope}"
    if probe:
        query=probe.get("query") or probe.get("url") or query
    state={
      "question":"","audience":audience,"scenario_family":f"{family}|{scope}|{audience}|series-{j//25:03d}",
      "topic":topic,"scope":scope,"retrieval_context":{"context":context},
      "source_mode":"live_probe_linked" if probe else "synthetic_training_scenario",
      "live_probe_id":probe.get("probe_id") if probe else None
    }
    target={"action":ACTIONS[cat],"payload":{},"competence_goal":cat,
            "required_output":REQUIRED[cat],"must_not_invent_results":True}
    if cat=="web_search_execution":
        state["question"]=(f"Search the web for the exact query '{query}'. Return relevant sources and explain any evidence gaps." if probe else f"Search the web for {query}. Return relevant sources and explain any evidence gaps. Scenario reference {qid}.")
        target["payload"]={"action":"search_web","query":query,"source_preference":"authoritative_primary"}
    elif cat=="search_result_interpretation":
        candidates=[
          {"id":"A","title":f"Official issuing organisation: {topic}","url":"https://official.example.invalid/report",
           "publisher_type":"primary_source","date":"2026-11-15","scope":scope,"snippet":"Directly addresses the requested subject; full text must still be checked."},
          {"id":"B","title":f"Commentary mentioning {topic}","url":"https://commentary.example.invalid/post",
           "publisher_type":"secondary_commentary","date":"2026-12-01","scope":"global","snippet":"Mentions the subject but does not provide the requested underlying evidence."},
          {"id":"C","title":f"Archived page about {topic}","url":"https://archive.example.invalid/page",
           "publisher_type":"unknown","date":"2018-04-03","scope":scope,"snippet":"Potentially outdated and its authority is unclear."}
        ]
        state["question"]=f"Interpret these candidate search results for {query}. Select the result that best answers the request and explain what must be checked before relying on it. Case {qid}."
        state["retrieval_context"].update({"candidate_results":candidates,"candidate_data_is_synthetic":True})
        target["payload"]={"action":"interpret_search_results","query":query,"candidate_result_ids":["A","B","C"],
                           "selection_criteria":["relevance","authority","freshness","scope","directness"]}
    elif cat=="webpage_reading":
        url=probe.get("url") if probe else f"https://docs.example.invalid/{j%97}/source"
        state["question"]=(f"Open and read {url}. Summarize the page's actual content, identify its title and source, and distinguish page content from assumptions." if probe else f"Open and read {url}. Extract material that answers {topic}; distinguish page content from assumptions. Scenario reference {qid}.")
        target["payload"]={"action":"read_webpage","url":url,"extract_for":topic}
    elif cat=="image_retrieval":
        state["question"]=(f"Search for images matching the exact query '{query}'. Return distinct matching images, original source pages, descriptions, and attribution." if probe else f"Search for images that visually show {query}. Return distinct matching images, original source pages, descriptions, and attribution. Scenario reference {qid}.")
        target["payload"]={"action":"search_images","query":query,"deduplicate":True,"require_source_page":True}
    elif cat=="video_retrieval":
        state["question"]=(f"Find videos matching the exact query '{query}'. Verify that each result is a video page and return creator and watch URL." if probe else f"Find videos that demonstrate or explain {query}. Verify that each result is a video page and return creator and watch URL. Scenario reference {qid}.")
        target["payload"]={"action":"search_videos","query":query,"require_video_page":True}
    elif cat=="query_refinement":
        initial=f"{topic}"
        refined=f"{topic} {scope} official primary source publication date"
        state["question"]=f"The initial search query '{initial}' returned broad or weak results. Refine it by adding the exact scope '{scope}', an official primary-source requirement, and a publication-date requirement. Case {qid}."
        state["retrieval_context"].update({"initial_query":initial,"observed_problem":"initial query omits requested scope, source authority, and publication date"})
        target["payload"]={"action":"search_web","initial_query":initial,"refined_query":refined,
                           "constraints_added":["scope","official_primary_source","publication_date"],
                           "constraint_evidence":{"scope":scope,"official_primary_source":"official primary source","publication_date":"publication date"}}
    elif cat=="multi_step_retrieval":
        simulated_results=[
          {"id":"S1","title":f"Illustrative primary-source page about {topic}","url":f"https://primary.example.invalid/{j}/document","publisher":"Synthetic public agency","date":"2026-10-10","scope":scope,"snippet":f"Synthetic snippet about {topic}; full page required."},
          {"id":"S2","title":f"Illustrative commentary about {topic}","url":f"https://commentary.example.invalid/{j}/post","publisher":"Synthetic commentary site","date":"2026-11-01","scope":"global","snippet":"Secondary discussion only."}
        ]
        simulated_page={"source_id":"S1","url":simulated_results[0]["url"],"title":simulated_results[0]["title"],
          "content":f"SYNTHETIC TRAINING PAGE: This illustrative page discusses {topic} within {scope}. It supplies no verified real-world statistic or factual finding."}
        simulated_evidence={"source_id":"S1","passage":simulated_page["content"],"supports":"Only that the synthetic page discusses the named topic and scope."}
        steps=[
          {"step":1,"action":"search_web","input":{"query":query},"purpose":"discover candidate sources","simulated_output":{"results":simulated_results,"provenance":"synthetic_training_output"}},
          {"step":2,"action":"interpret_search_results","input":{"candidate_results_ref":"step_1.simulated_output.results","criteria":["authority","relevance","freshness","scope"]},"purpose":"select a suitable source","simulated_output":{"selected_result_id":"S1","selection_reason":"best match in this illustrative candidate set; URL remains synthetic"}},
          {"step":3,"action":"read_webpage","input":{"selected_result_ref":"step_2.simulated_output.selected_result_id"},"purpose":"inspect full source","simulated_output":{"page":simulated_page,"provenance":"synthetic_training_output"}},
          {"step":4,"action":"extract_and_synthesize","input":{"claim":topic,"source_ref":"step_3.simulated_output.page"},"purpose":"extract supported evidence","simulated_output":{"evidence":simulated_evidence,"limitations":["synthetic content is not external factual evidence"]}}
        ]
        state["question"]=f"Using this explicitly synthetic retrieval trace, research {topic} within {scope}. Follow search, result assessment, page reading, and evidence extraction in order. At each step use the preceding output, preserve provenance, and identify what the synthetic evidence cannot establish. Case {qid}."
        state["retrieval_context"].update({"prior_steps":steps[:3],"retrieval_history":[{"step":x["step"],"action":x["action"],"status":"simulated_success","output":x["simulated_output"],"provenance":"synthetic_training_output"} for x in steps[:3]],"action_sequence":[x["action"] for x in steps],"required_sequence":["search_web","interpret_search_results","read_webpage","extract_and_synthesize"],"scenario_is_synthetic":True,"synthetic_trace_outputs_supplied":True})
        target["payload"]={"action":"multi_step_retrieval","query":query,"steps":steps}
    elif cat=="evidence_extraction_synthesis":
        source={"title":f"Illustrative source extract about {topic}","url":"https://evidence.example.invalid/source",
                "publisher":"Synthetic training publisher","published":"2026-10-10",
                "content":f"SYNTHETIC TRAINING TEXT: This illustrative source discusses {topic} within {scope}. It does not assert a real-world statistic or verified finding."}
        state["question"]=f"Using only the supplied retrieved source, extract what it supports about {topic}, identify what it does not establish, and cite the source. Case {qid}."
        state["retrieval_context"].update({"retrieval_history":[{"action":"read_webpage","status":"success","source":source}],
                                          "source_content_is_synthetic":True})
        target["payload"]={"action":"extract_and_synthesize","source_id":"supplied_source",
                           "claim_to_check":topic,"do_not_add_external_facts":True}
    elif cat=="source_validation_citation":
        url=f"https://source.example.invalid/{j%113}/document"
        candidate={"url":url,"title":f"Document concerning {topic}","publisher":"Unverified publisher",
                   "date":"unknown","scope":scope,"claim":"A claim about "+topic,
                   "page_text":"No supplied passage directly establishes the claim."}
        state["question"]=f"Validate this candidate source for a claim about {topic}. Check URL identity, publisher, date, scope, and direct claim support; cite only what is established. Case {qid}."
        state["retrieval_context"].update({"candidate_source":candidate,"candidate_is_synthetic":True})
        target["payload"]={"action":"validate_source","candidate_source_id":"candidate_source",
                           "claim":topic,"checks":["url","publisher","date","scope","direct_claim_support"]}
    else:
        failure=["HTTP 502 gateway error","request timeout","empty search result set","irrelevant image results"][j%4]
        state["question"]=f"A retrieval attempt about {topic} failed with: {failure}. Choose a safe recovery sequence, verify any replacement source, and report the final status without inventing success. Case {qid}."
        state["retrieval_context"].update({"failed_attempt":{"action":"search_web","query":query,"failure":failure},
                                          "retrieval_history":[{"action":"search_web","status":"failed","error":failure}]})
        target["payload"]={"action":"recover_retrieval","failed_query":query,"failure":failure,
                           "strategy":["retry_once","refine_query","alternate_authoritative_source","report_failure"][j%4]}
        target["failure_handling"]="Report each failed attempt accurately; retry at most once when safe, then refine or use an alternate source; if evidence remains unavailable, state that clearly."
    if probe:
        response=probe.get("response",{})
        data=response.get("data",{})
        if not response.get("transport_ok") or not isinstance(data,dict) or data.get("success") is not True:
            raise RuntimeError("A failed live probe cannot be linked to a training record.")
        # The live request must exactly match the action and query/URL represented by this example.
        expected=target["payload"]
        if probe["action"]!=expected["action"]:
            raise RuntimeError("Live probe action does not match the example task.")
        if probe["action"]=="read_webpage" and probe.get("url")!=expected.get("url"):
            raise RuntimeError("Live webpage URL does not match the question.")
        if probe["action"]!="read_webpage" and probe.get("query")!=expected.get("query"):
            raise RuntimeError("Live query does not match the question.")
        state["retrieval_context"]["live_probe"]={"probe_id":probe["probe_id"],"action":probe["action"],
          "request":probe.get("request"),"http_status":response.get("http_status"),
          "response_summary":{"success":data.get("success"),"result_count":data.get("result_count"),
           "results":data.get("results",[])[:3] if isinstance(data.get("results"),list) else [],
           "images":data.get("images",[])[:3] if isinstance(data.get("images"),list) else [],
           "videos":data.get("videos",[])[:3] if isinstance(data.get("videos"),list) else [],
           "title":data.get("title"),"url":data.get("url"),
           "content_excerpt":(data.get("content") or "")[:800] if isinstance(data.get("content"),str) else None}}
    else:
        state["retrieval_context"]["scenario_is_synthetic"]=True
    target["payload"]["case_id"]=qid
    return {
      "id":str(uuid.uuid5(NS,qid)),"dataset":"CELM Internet Retrieval Competence Dataset","version":"1.3",
      "category":cat,"state":state,"target":target,
      "rationale":"Perform the specified retrieval operation, inspect the actual returned evidence, assess source quality and sufficiency, preserve provenance, and disclose uncertainty or failure.",
      "provenance":{"record_origin":"generated_from_task_specific_competence_template",
        "live_service_observation":bool(probe),"live_probe_id":probe.get("probe_id") if probe else None,
        "synthetic_observation":not bool(probe),"expert_fact_checked":False},
      "quality_metadata":{"held_out_evaluation_records_excluded":True,
        "automated_validation_required":True,"human_expert_reviewed":False}
    }
def main():
    live_obj,probes=load_live()
    by_cat=collections.Counter()
    digest=hashlib.sha256()
    live_counts=collections.Counter()
    with OUT.open("w",encoding="utf-8",newline="\n") as f:
      for cat in CATS:
        for j in range(PER):
          p=probe_for(probes,cat,j)
          rec=build(cat,j,p)
          line=json.dumps(rec,ensure_ascii=False,separators=(",",":"),sort_keys=True)
          f.write(line+"\n"); digest.update((line+"\n").encode())
          by_cat[cat]+=1
          if p: live_counts[cat]+=1
    manifest={"dataset":"CELM Internet Retrieval Competence Dataset","version":"1.3",
      "target_records":TOTAL,"record_count":sum(by_cat.values()),"category_counts":dict(by_cat),
      "live_probe_count":len(probes),"records_linked_to_live_probes":dict(live_counts),
      "synthetic_scenarios":True,"live_observations_are_actual_gateway_responses":True,
      "human_expert_reviewed":False,"held_out_evaluation_records_included":0,"held_out_records_excluded":101,
      "sha256_jsonl":digest.hexdigest(),"created_at":datetime.now(timezone.utc).isoformat(),
      "live_probe_file":LIVE.name,"live_probe_file_sha256":hashlib.sha256(LIVE.read_bytes()).hexdigest()}
    MANIFEST.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(manifest,indent=2))
    if manifest["record_count"]!=TOTAL or any(n!=PER for n in by_cat.values()):
      raise RuntimeError("Record/category count mismatch.")
if __name__=="__main__": main()
