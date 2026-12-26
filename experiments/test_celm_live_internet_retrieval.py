#!/usr/bin/env python3
"""Live internet-retrieval test of the current CELM neural-network checkpoint."""
from __future__ import annotations
import json
import os
import sys
import urllib.request
import urllib.error
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference.celm_chat import CELMChat

OUT = Path("celm-live-internet-retrieval-report.json")
CASES = [
    {"id":"python_latest_release","question":"Search the internet and use an official Python.org source to identify the latest stable Python release and its exact release date. Give the source URL."},
    {"id":"uganda_population_2026","question":"Find the latest official estimate of Uganda's population available as of December 2026. Identify the publishing organization, estimate year, figure and exact source URL. If no 2026 estimate is available, say so rather than guessing."},
    {"id":"supabase_latest_release","question":"Search the internet for the latest official Supabase platform release or changelog entry. Read the official source and summarize the main change with its date and URL."},
    {"id":"multi_step_python_changes","question":"Find the latest stable Python release, open its official release announcement, and explain the important changes described there. Cite the official page URL."},
]

class LiveGateway:
    """Executes only actions emitted by CELM; no sufficiency policy lives here."""
    def __init__(self):
        self.url = os.environ["CELM_RETRIEVAL_URL"].strip()
        self.key = os.environ["SUPABASE_SERVICE_ROLE_KEY"].strip()
        if not self.url or not self.key:
            raise RuntimeError("Missing retrieval gateway credentials.")
    def call(self, payload):
        req = urllib.request.Request(
            self.url, data=json.dumps(payload).encode(), method="POST",
            headers={"Content-Type":"application/json","apikey":self.key,"Authorization":f"Bearer {self.key}"})
        try:
            with urllib.request.urlopen(req, timeout=40) as response:
                result=json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:
            detail=exc.read().decode("utf-8","replace")[:500]
            raise RuntimeError(f"Gateway HTTP {exc.code}: {detail}") from exc
        if not isinstance(result,dict) or result.get("success") is not True:
            raise RuntimeError(f"Gateway returned failure: {result}")
        return result
    def execute(self, decision):
        action=decision.get("action")
        output=[]
        if action=="search_web":
            query=decision.get("query")
            if not isinstance(query,str) or len(query.strip())<2:
                raise ValueError("search_web requires a usable query")
            result=self.call({"action":"search_web","query":query.strip()})
            for i,item in enumerate(result.get("results",[])[:8],1):
                url=item.get("url") or item.get("link") or item.get("source_url")
                if isinstance(url,dict): url=url.get("uri")
                if isinstance(url,str) and url.startswith(("https://","http://")):
                    output.append({"kind":"web_search_result","id":f"WEB{i}","title":str(item.get("title") or "Search result")[:250],"url":url,"content":str(item.get("snippet") or item.get("description") or "")[:1000]})
            return output
        if action=="read_webpage":
            urls=decision.get("urls",[])
            if isinstance(urls,str): urls=[urls]
            if not isinstance(urls,list) or not urls: raise ValueError("read_webpage requires URLs")
            for url in urls[:4]:
                if isinstance(url,str) and url.startswith(("https://","http://")):
                    page=self.call({"action":"read_webpage","url":url})
                    output.append({"kind":"web","id":f"PAGE{len(output)+1}","title":str(page.get("title") or "Retrieved webpage")[:250],"url":str(page.get("url") or url),"content":str(page.get("content") or "")[:5000]})
            return output
        if action=="search_internal":
            queries=decision.get("queries",[])
            if isinstance(queries,str): queries=[queries]
            if not isinstance(queries,list) or not queries: raise ValueError("search_internal requires queries")
            for query in queries[:3]:
                if isinstance(query,str) and len(query.strip())>=2:
                    result=self.call({"action":"search_internal","query":query.strip()})
                    for item in result.get("results",[])[:8]:
                        output.append({"kind":"internal","id":str(item.get("id") or ""),"title":str(item.get("title") or "Internal result"),"content":str(item.get("content") or "")[:1400]})
            return output
        raise ValueError(f"Unsupported retrieval action: {action}")

def main():
    model=CELMChat()
    gateway=LiveGateway()
    results=[]
    for case in CASES:
        evidence=[]; actions=[]; final=None
        for turn in range(6):
            try: decision=model.decide(case["question"],evidence)
            except Exception as exc:
                actions.append({"turn":turn+1,"decision_error":f"{type(exc).__name__}: {exc}"}); break
            event={"turn":turn+1,"neural_network_decision":decision}; actions.append(event)
            action=decision.get("action")
            if action=="answer":
                final={"status":"answer","answer":decision.get("answer"),"citation_ids":decision.get("citation_ids",[])}; break
            if action=="insufficient":
                final={"status":"insufficient","reason":decision.get("reason")}; break
            try:
                returned=gateway.execute(decision)
                event["retrieval_executed"]=True; event["returned_count"]=len(returned); event["retrieved_sources"]=returned
                known={(x.get("kind"),x.get("url"),x.get("title")) for x in evidence}
                for item in returned:
                    key=(item.get("kind"),item.get("url"),item.get("title"))
                    if key not in known:
                        item["id"]=f"E{len(evidence)+1}"; evidence.append(item); known.add(key)
            except Exception as exc:
                event["retrieval_executed"]=False; event["execution_error"]=f"{type(exc).__name__}: {exc}"
        searches=[a for a in actions if a.get("neural_network_decision",{}).get("action")=="search_web" and a.get("retrieval_executed")]
        reads=[a for a in actions if a.get("neural_network_decision",{}).get("action")=="read_webpage" and a.get("retrieval_executed")]
        results.append({"case_id":case["id"],"question":case["question"],"actions":actions,"final":final,"evidence_count":len(evidence),"evidence":evidence,"web_search_calls_executed":len(searches),"webpage_reads_executed":len(reads),"internet_retrieval_pass":bool(searches) and bool(evidence),"multi_step_reading_observed":bool(searches and reads)})
        print(json.dumps(results[-1],ensure_ascii=False),flush=True)
    report={"test_name":"CELM live internet retrieval test","status":"completed","checkpoint":os.getenv("CELM_CHECKPOINT"),"tokenizer":os.getenv("CELM_TOKENIZER"),"case_count":len(results),"internet_retrieval_cases_passed":sum(x["internet_retrieval_pass"] for x in results),"multi_step_cases_observed":sum(x["multi_step_reading_observed"] for x in results),"results":results,"training_performed":False,"database_writes_performed":False,"held_out_evaluation_records_used":0,"note":"Retrieval pass means CELM selected web search and the live gateway returned sources. Factual correctness and citation quality must be reviewed separately."}
    OUT.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="results"},ensure_ascii=False),flush=True)
if __name__=="__main__": main()
