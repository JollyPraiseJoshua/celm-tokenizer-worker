#!/usr/bin/env python3
"""Capture a small, real sample of CELM internet-retrieval gateway responses.

This is a read-only live probe. It does not train CELM or write to Supabase.
Authentication uses the GitHub Actions OIDC identity accepted by celm-retrieval-eval.
"""
from __future__ import annotations
import json, os, time, uuid
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from pathlib import Path

ENDPOINT=os.environ["CELM_RETRIEVAL_URL"]
API_KEY=os.environ["SUPABASE_PUBLISHABLE_KEY"]
AUDIENCE=os.environ.get("GITHUB_OIDC_AUDIENCE","celm-retrieval-evaluation")
OUT=Path("celm-internet-retrieval-live-probes.json")
NAMESPACE=uuid.UUID("c9274a15-71e2-4a69-80b4-2f9d36b43b27")

def oidc_token():
    url=os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"]
    token=os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"]
    sep="&" if "?" in url else "?"
    req=Request(url+sep+"audience="+AUDIENCE,headers={"Authorization":f"Bearer {token}"})
    with urlopen(req,timeout=20) as r: data=json.loads(r.read().decode())
    value=data.get("value")
    if not value: raise RuntimeError("GitHub Actions OIDC token was not issued.")
    return value

HEADERS={"Content-Type":"application/json","apikey":API_KEY,"Authorization":f"Bearer {oidc_token()}"}

def call(action,query=None,url=None):
    body={"action":action}
    if query is not None: body["query"]=query
    if url is not None: body["url"]=url
    raw=json.dumps(body).encode()
    req=Request(ENDPOINT,data=raw,headers=HEADERS,method="POST")
    started=time.time()
    try:
        with urlopen(req,timeout=70) as r:
            payload=r.read(300000).decode("utf-8",errors="replace")
            status=r.status
        try: data=json.loads(payload)
        except Exception: data={"unparsed_response":payload[:12000]}
        return {"http_status":status,"transport_ok":200<=status<300,
                "elapsed_seconds":round(time.time()-started,3),"data":data}
    except HTTPError as e:
        payload=e.read(30000).decode("utf-8",errors="replace")
        try: data=json.loads(payload)
        except Exception: data={"unparsed_response":payload[:12000]}
        return {"http_status":e.code,"transport_ok":False,
                "elapsed_seconds":round(time.time()-started,3),"data":data}
    except Exception as e:
        return {"http_status":None,"transport_ok":False,
                "elapsed_seconds":round(time.time()-started,3),
                "error":f"{type(e).__name__}: {e}"}

def get_urls(data):
    if not isinstance(data,dict): return []
    urls=[]
    for item in data.get("results",[]) if isinstance(data.get("results"),list) else []:
        if isinstance(item,dict):
            u=item.get("url") or item.get("link")
            if isinstance(u,str) and urlparse(u).scheme in ("http","https") and urlparse(u).netloc:
                urls.append(u)
    return list(dict.fromkeys(urls))

def main():
    probes=[]
    cases=[
      ("search_web","latest official Python release announcement"),
      ("search_web","Uganda Bureau of Statistics latest population estimate report"),
      ("search_web","NASA official latest Artemis mission update"),
      ("search_images","Murchison Falls Uganda landscape photographs"),
      ("search_images","labelled diagram of a photovoltaic solar cell"),
      ("search_images","African grey parrot close-up photographs"),
      ("search_videos","how photovoltaic solar panels generate electricity educational video"),
      ("search_videos","Murchison Falls Uganda official tourism video"),
      ("search_videos","Python programming tutorial functions beginner video"),
    ]
    for index,(action,query) in enumerate(cases,1):
        result=call(action,query=query)
        probes.append({
          "probe_id":str(uuid.uuid5(NAMESPACE,f"{action}:{index}:{query}")),
          "action":action,"query":query,"request":{"action":action,"query":query},
          "observed_at":datetime.now(timezone.utc).isoformat(),"response":result,
          "response_provenance":"live_gateway_http_response",
        })
        print(json.dumps({"probe":index,"action":action,"http_status":result.get("http_status"),
                          "transport_ok":result.get("transport_ok")}),flush=True)

    web=[p for p in probes if p["action"]=="search_web"]
    urls=[]
    for p in web: urls.extend(get_urls(p["response"].get("data",{})))
    # Prefer stable, content-rich public pages for the read_webpage acceptance probes.
    # Search-result URLs remain additional candidates, but cannot displace these baselines.
    fallback=[
      "https://docs.python.org/3/tutorial/index.html",
      "https://www.nasa.gov/about/",
      "https://www.iana.org/domains/reserved",
    ]
    urls=list(dict.fromkeys(fallback+urls))[:3]
    for index,url in enumerate(urls,1):
        result=call("read_webpage",url=url)
        probes.append({
          "probe_id":str(uuid.uuid5(NAMESPACE,f"read_webpage:{index}:{url}")),
          "action":"read_webpage","url":url,"request":{"action":"read_webpage","url":url},
          "observed_at":datetime.now(timezone.utc).isoformat(),"response":result,
          "response_provenance":"live_gateway_http_response",
        })
        data=result.get("data",{})
        content=data.get("content") if isinstance(data,dict) else None
        print(json.dumps({"probe":len(probes),"action":"read_webpage","http_status":result.get("http_status"),
                          "content_characters":len(content) if isinstance(content,str) else 0}),flush=True)

    report={
      "dataset":"CELM Internet Retrieval Competence Dataset v1.0",
      "captured_at":datetime.now(timezone.utc).isoformat(),
      "endpoint_kind":"CELM retrieval evaluation gateway",
      "authentication":"GitHub Actions OIDC; no service-role key in the workflow",
      "live_probe_count":len(probes),
      "probes":probes,
      "database_writes_performed":False,
      "training_performed":False,
    }
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    # Do not let failed HTTP responses masquerade as successful live competence evidence.
    failures=[]
    for probe in probes:
        response=probe.get("response",{})
        data=response.get("data",{})
        action=probe.get("action")
        successful=(response.get("transport_ok") is True and isinstance(data,dict)
                    and data.get("success") is True)
        if action=="read_webpage":
            successful = successful and isinstance(data.get("content"),str) and len(data["content"].strip())>=200
        if not successful:
            failures.append({"probe_id":probe.get("probe_id"),"action":action,
                             "http_status":response.get("http_status"),
                             "error":data.get("error") if isinstance(data,dict) else response.get("error")})
    if failures:
        raise RuntimeError("Live retrieval acceptance gate failed; failed probes: "+json.dumps(failures))
    if len([p for p in probes if p["action"]=="search_web"])<3: raise RuntimeError("Text-search live probes were not all captured.")
    if not any(p["action"]=="search_images" for p in probes): raise RuntimeError("No image-search live probe captured.")
    if not any(p["action"]=="search_videos" for p in probes): raise RuntimeError("No video-search live probe captured.")
    if not any(p["action"]=="read_webpage" for p in probes): raise RuntimeError("No webpage-read live probe captured.")
    print(json.dumps({"live_probe_count":len(probes),"actions":{a:sum(p["action"]==a for p in probes) for a in sorted({p["action"] for p in probes})},
                      "database_writes_performed":False,"output":str(OUT)},indent=2))

if __name__=="__main__": main()
