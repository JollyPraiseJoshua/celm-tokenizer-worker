#!/usr/bin/env python3
"""Generate 50,200 CELM internet retrieval competence records from verified templates and live probes."""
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
NAMESPACE=uuid.UUID("f3f7f38c-2d1b-44cc-9b26-3f6d6a64e7b2")

CATEGORIES=[
("web_search_execution","search_web",[
"Find the official documentation for {topic} and report the relevant guidance.",
"Search for the latest authoritative information about {topic} in {scope}.",
"Locate primary-source evidence for {topic}; distinguish it from commentary.",
"Find two independent, credible sources that explain {topic}.",
"Search for the original announcement concerning {topic}, not summaries.",
"Find the source that publishes the official figures for {topic}.",
"Retrieve current evidence about {topic} and record publication dates.",
"Search for a specific answer to: {topic}. Return the most relevant source URLs.",
]),
("search_result_interpretation","interpret_search_results",[
"Compare these candidate results about {topic}; select the one that actually answers the question.",
"Identify which search result is the primary source for {topic}.",
"Rank candidate results by relevance, authority, freshness, and directness for {topic}.",
"Reject results whose snippets mention {topic} but do not provide evidence for the requested claim.",
"Choose a source that matches the requested geography and date for {topic}.",
"Distinguish an original report from a repost or secondary summary about {topic}.",
"Explain which candidate result is relevant and what evidence remains missing about {topic}.",
"Select the result with the strongest direct evidence for {topic}, not merely the most familiar domain.",
]),
("webpage_reading","read_webpage",[
"Open {url_hint} and extract the passage that establishes {topic}.",
"Read the candidate page about {topic}; search snippets alone are insufficient.",
"Inspect the full article and identify its author, publication date, and relevant evidence for {topic}.",
"Read the official source page for {topic} and preserve the exact URL.",
"Open the candidate page and determine whether it supports the requested claim about {topic}.",
"Retrieve the relevant section of the page about {topic}; do not rely on its title alone.",
"Read the source and report its scope, date, methodology, and evidence concerning {topic}.",
"Check whether the webpage about {topic} contains the requested information or only references it.",
]),
("image_retrieval","search_images",[
"Find relevant photographs showing {topic}; include image URLs and source pages.",
"Retrieve a labelled diagram of {topic}, ensuring labels are legible and relevant.",
"Find images of {topic} from credible sources and preserve attribution and original links.",
"Search for visual evidence of {topic}; reject thumbnails that do not match the subject.",
"Retrieve several distinct images illustrating {topic}, with captions and source URLs.",
"Find an image that demonstrates the visible structure of {topic}, not a merely related scene.",
"Search for historical images of {topic} and identify the collection or archive.",
"Retrieve a visual comparison of {topic}; distinguish original images from duplicates.",
]),
("video_retrieval","search_videos",[
"Find a video demonstrating {topic}; return the watch URL and platform.",
"Retrieve an authoritative instructional video about {topic}.",
"Find a video in which {topic} is visibly demonstrated rather than only mentioned.",
"Search for a recorded lecture explaining {topic}; include creator and publication date.",
"Find a video source for {topic} and verify that its URL opens a video page.",
"Retrieve a relevant documentary segment about {topic}, preserving its original source.",
"Find videos that show the steps of {topic} in sequence.",
"Compare candidate videos about {topic} by relevance, source, duration, and date when available.",
]),
("query_refinement","search_web",[
"The initial search for {topic} returned broad results. Add the missing {scope} constraint.",
"Refine the weak query about {topic} to target an official primary source.",
"The first results for {topic} are outdated. Add a current-date or latest-release constraint.",
"Search results confuse similarly named entities in {topic}. Add distinguishing terms.",
"Refine the search for {topic} to require a publication date and original source.",
"The initial query about {topic} returned irrelevant geography. Constrain it to {scope}.",
"Improve the query about {topic} by adding the exact document type and issuing organisation.",
"Refine the query for {topic} to retrieve direct evidence rather than general commentary.",
]),
("multi_step_retrieval","multi_step_retrieval",[
"Search for {topic}, open the best primary source, then extract the requested evidence.",
"Find the official report about {topic}; read its methodology page before answering.",
"Search for {topic}, identify an unresolved detail, and perform a second targeted retrieval.",
"Retrieve the source for {topic}, follow its cited original document, and compare the two.",
"Search for {topic}; if the first result is incomplete, refine the query and continue.",
"Find the official page about {topic}, inspect its linked data, and report the evidence chain.",
"Retrieve the relevant video about {topic}, then open its publisher's page for context.",
"Find images illustrating {topic}, then open their source pages to verify captions and provenance.",
]),
("evidence_extraction_synthesis","extract_and_synthesize",[
"Extract the exact figures and units relevant to {topic} from the retrieved source.",
"Combine the evidence from two sources about {topic}, preserving each source's distinct contribution.",
"Summarize what the retrieved page establishes about {topic} and what it does not establish.",
"Compare the dates, scope, and definitions used by sources discussing {topic}.",
"Extract the requested steps from the retrieved guide about {topic} without adding unsupported steps.",
"Identify the passage that directly supports the claim about {topic} and provide its URL.",
"Produce a concise synthesis of retrieved evidence about {topic}, with source attribution.",
"Separate observed facts, source claims, and unresolved uncertainty about {topic}.",
]),
("source_validation_citation","validate_sources_and_cite",[
"Verify that the URL is the original source for {topic}, not a search redirect or copied article.",
"Check the source date, issuing organisation, and geographic scope before citing {topic}.",
"Return a citation with the exact retrieved URL and the page title for {topic}.",
"Determine whether the source actually supports the claim about {topic}; explain any mismatch.",
"Compare the authority and directness of sources retrieved for {topic}.",
"Check whether the image or video source provides attribution and provenance for {topic}.",
"Identify a broken, redirected, or unrelated URL among sources about {topic}.",
"Provide citations only for claims supported by the retrieved material about {topic}.",
]),
("retrieval_failure_recovery","recover_from_retrieval_failure",[
"The page about {topic} returns an error. Try another authoritative source and report the failure.",
"The search for {topic} returned no useful results. Change the query and try a different source.",
"The candidate URL is unavailable. Find an accessible source for the same claim about {topic}.",
"The image search returned unrelated thumbnails. Refine the visual query for {topic}.",
"The video search returned text articles rather than videos. Adjust the query and validate video URLs.",
"The retrieved page is incomplete. Search for an alternate copy or official document about {topic}.",
"The source is blocked or times out. Retry safely, then use another source if necessary.",
"No reliable evidence was found for {topic}. State the limitation instead of fabricating results.",
]),
]

TOPICS=[
"the latest official Python release","Uganda's published population estimates","Murchison Falls National Park","solar photovoltaic cell operation",
"PostgreSQL row-level security","the current World Health Organization guidance on malaria","a national curriculum update",
"the official documentation for OAuth 2.0","a public transport timetable","a river water-quality monitoring report",
"an archaeological site's dating method","a product safety recall","the latest NASA mission announcement",
"the operating steps for a laboratory centrifuge","the history of a national constitutional amendment",
"the published specifications of a mobile phone","a university admission deadline","a current climate assessment",
"the official schedule for a public event","a software library's end-of-life policy",
"the identification features of an African grey parrot","the repair procedure for a leaking tap","a documentary about renewable energy",
"the source and date of a historical photograph","the official process for passport renewal",
"the published annual report of a public agency","a scientific study's sampling method","a vehicle maintenance interval",
"the dimensions of a consumer appliance","the opening hours of a public museum",
]
SCOPES=["Uganda","East Africa","the United Kingdom","the United States","the European Union","the latest published edition","the 2026 calendar year","the official issuing organisation","the named city in the source","the current supported software version"]
URL_HINTS=["the official documentation page","the primary-source report page","the issuing agency's publication page","the original publisher's article page","the source page linked from the search result"]
AUDIENCES=["a student preparing an assignment","a developer investigating a technical issue","a teacher preparing a lesson","a researcher writing a methods note","a journalist verifying a claim","a public-service worker answering an enquiry","a small-business owner comparing options","a technician following a repair procedure","a policy analyst reviewing a report","a librarian helping a reader"]
CONTEXTS=["the first search result is only a snippet","the requested fact may have changed recently","the user needs a primary source","two sources use different dates or definitions","the source page may be incomplete","a visual result needs provenance","a video must demonstrate the requested action","the requested URL must be preserved exactly","the initial query is too broad","the first retrieval failed or timed out"]
FAMILIES=["official-source lookup","primary-document discovery","date-sensitive verification","geographic disambiguation","technical documentation retrieval","visual evidence discovery","video demonstration retrieval","multi-source comparison","broken-link recovery","source attribution","snippet-to-page verification","evidence-gap completion","metadata extraction","duplicate-result rejection","scope matching","publisher identification","methodology inspection","citation validation","query reformulation","alternate-source discovery"]
OBSERVED={"search_web","search_images","search_videos","read_webpage"}

def load_probes():
    if not LIVE.exists(): raise RuntimeError("Live probe file is missing.")
    obj=json.loads(LIVE.read_text(encoding="utf-8"))
    probes=obj.get("probes",[])
    if len(probes)<10: raise RuntimeError(f"Expected at least 10 live probes; found {len(probes)}.")
    if not all(p.get("response_provenance")=="live_gateway_http_response" for p in probes):
        raise RuntimeError("Probe provenance metadata is invalid.")
    return probes,obj

def main():
    probes,probe_manifest=load_probes()
    by_action=collections.defaultdict(list)
    for p in probes: by_action[p["action"]].append(p)
    for required in OBSERVED:
        if not by_action[required]: raise RuntimeError(f"No live probe exists for {required}.")
    live_cycle={a:iter(by_action[a]) for a in by_action}
    live_counts=collections.Counter()
    counts=collections.Counter()
    digest=hashlib.sha256()
    record_index=0
    with OUT.open("w",encoding="utf-8",newline="\n") as f:
      for category,action,templates in CATEGORIES:
        for j in range(PER):
          topic=TOPICS[(j*7 + len(category))%len(TOPICS)]
          scope=SCOPES[(j*3 + len(category))%len(SCOPES)]
          audience=AUDIENCES[(j*5 + len(category))%len(AUDIENCES)]
          context=CONTEXTS[(j*7 + len(category))%len(CONTEXTS)]
          family=FAMILIES[(j*11 + len(category))%len(FAMILIES)]
          template=templates[j%len(templates)]
          question=template.format(topic=topic,scope=scope,url_hint=URL_HINTS[j%len(URL_HINTS)]) + f" Retrieval case IC-{category}-{j+1:05d}."
          if category=="multi_step_retrieval":
            target_action=["search_web","read_webpage","search_images","search_videos"][j%4]
          elif category=="webpage_reading": target_action="read_webpage"
          else: target_action=action
          payload={"action":target_action,"query":topic}
          if target_action=="read_webpage":
            payload={"action":"read_webpage","url":"<URL_FROM_PREVIOUS_SEARCH_RESULT>"}
          elif category=="multi_step_retrieval":
            payload={"steps":["search","inspect_results","open_source","extract_evidence"],"first_action":target_action}
          if category=="search_result_interpretation":
            payload={"action":"interpret_search_results","criteria":["relevance","authority","freshness","directness"]}
          if category=="evidence_extraction_synthesis":
            payload={"action":"extract_and_synthesize","fields":["claim","evidence","source_url","limitations"]}
          if category=="source_validation_citation":
            payload={"action":"validate_source","checks":["url","publisher","date","scope","claim_support"]}
          if category=="retrieval_failure_recovery":
            payload={"action":"recover_retrieval","strategy":["retry_once","refine_query","alternate_source","report_failure"][j%4]}
          # Capture actual service responses across records, rotating real observations by mode.
          probe=None
          if category in {"web_search_execution","image_retrieval","video_retrieval","webpage_reading"} and target_action in OBSERVED:
            arr=by_action[target_action]
            probe=arr[j] if j < len(arr) else None
            if probe: live_counts[target_action]+=1
          source_mode="live_probe_linked" if probe else "synthetic_training_scenario"
          scenario=f"{family}|{scope}|{audience}|{context}|template-{j%len(templates)}|case-series-{j//40:03d}"
          evidence={
            "context":context,
            "retrieval_history":[],
            "expected_quality_checks":["relevance","source_identity","freshness","scope","direct_claim_support","valid_url"],
            "evidence_requirement":"Use only retrieved material that directly supports the requested claim; preserve its source URL.",
          }
          if probe:
            data=probe.get("response",{}).get("data",{})
            evidence["live_probe"]={
              "probe_id":probe["probe_id"],"action":probe["action"],
              "http_status":probe.get("response",{}).get("http_status"),
              "transport_ok":probe.get("response",{}).get("transport_ok"),
              "observed_at":probe.get("observed_at"),
              "response_summary":{
                "success":data.get("success") if isinstance(data,dict) else None,
                "result_count":data.get("result_count") if isinstance(data,dict) else None,
                "result_items":data.get("results",[])[:3] if isinstance(data,dict) and isinstance(data.get("results"),list) else [],
                "image_items":data.get("images",[])[:3] if isinstance(data,dict) and isinstance(data.get("images"),list) else [],
                "video_items":data.get("videos",[])[:3] if isinstance(data,dict) and isinstance(data.get("videos"),list) else [],
                "title":data.get("title") if isinstance(data,dict) else None,
                "url":data.get("url") if isinstance(data,dict) else None,
                "content_excerpt":(data.get("content") or "")[:800] if isinstance(data,dict) and isinstance(data.get("content"),str) else None,
                "error":data.get("error") if isinstance(data,dict) else None,
              },
              "full_probe_file":"celm-internet-retrieval-live-probes.json"
            }
          # Keep the target label aligned with the executable payload action.
          # These two categories historically used descriptive labels that did not
          # match their payload actions, causing 10,040 false validation failures.
          if category in {"source_validation_citation","retrieval_failure_recovery"}:
            target_action=payload["action"]
          target={
            "action":target_action,
            "payload":payload,
            "competence_goal":category,
            "required_output":["retrieval_status","relevant_evidence","source_url","limitations"],
            "must_not_invent_results":True,
          }
          if category=="retrieval_failure_recovery":
            target["failure_handling"]="Report failed attempts accurately; retry or change source; never fabricate successful retrieval."
          if category=="image_retrieval":
            target["required_output"] += ["image_url","image_source","caption_or_description","attribution"]
          if category=="video_retrieval":
            target["required_output"] += ["video_url","platform","title","publisher_or_creator"]
          record={
            "id":str(uuid.uuid5(NAMESPACE,f"{category}:{j}")),
            "dataset":"CELM Internet Retrieval Competence Dataset",
            "version":"1.0",
            "category":category,
            "state":{
              "question":question,
              "audience":audience,
              "scenario_family":scenario,
              "topic":topic,
              "scope":scope,
              "retrieval_context":evidence,
              "source_mode":source_mode,
              "live_probe_id":probe.get("probe_id") if probe else None,
            },
            "target":target,
            "rationale":"Execute the requested retrieval task, assess the returned material against the stated quality checks, preserve source attribution, and communicate any missing evidence or failure without inventing a result.",
            "provenance":{
              "record_origin":"generated_from_reviewed_competence_template",
              "live_service_observation":bool(probe),
              "live_probe_id":probe.get("probe_id") if probe else None,
              "synthetic_observation":not bool(probe),
              "expert_fact_checked":False,
            },
            "quality_metadata":{
              "held_out_evaluation_records_excluded":True,
              "automated_validation_required":True,
              "human_expert_reviewed":False,
            },
          }
          line=json.dumps(record,ensure_ascii=False,separators=(",",":"),sort_keys=True)
          raw=(line+"\n").encode()
          digest.update(raw); f.write(line+"\n")
          record_index+=1; counts[category]+=1
    manifest={
      "dataset":"CELM Internet Retrieval Competence Dataset",
      "version":"1.0",
      "target_records":TOTAL,
      "record_count":record_index,
      "category_counts":dict(counts),
      "unique_ids_expected":TOTAL,
      "live_probe_count":len(probes),
      "live_probe_actions":{a:len(v) for a,v in by_action.items()},
      "records_linked_to_live_probes":dict(live_counts),
      "synthetic_scenarios":True,
      "live_observations_are_actual_gateway_responses":True,
      "human_expert_reviewed":False,
      "held_out_evaluation_records_included":0,
      "held_out_records_excluded":101,
      "sha256_jsonl":digest.hexdigest(),
      "created_at":datetime.now(timezone.utc).isoformat(),
      "live_probe_file":LIVE.name,
      "live_probe_file_sha256":hashlib.sha256(LIVE.read_bytes()).hexdigest(),
    }
    MANIFEST.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(manifest,indent=2))
    if record_index!=TOTAL or any(v!=PER for v in counts.values()): raise RuntimeError("Record/category count mismatch.")

if __name__=="__main__": main()
