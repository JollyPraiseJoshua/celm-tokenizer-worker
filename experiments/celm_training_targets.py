"""Build task-conditioned examples aligned with CELM inference prompts."""
from __future__ import annotations
import json, re
from collections import Counter
from typing import Any
from celm_prompt_format import build_bounded_prompt

SUPPORTED = {"search_internal":"INTERNAL", "search_web":"WEB", "search_images":"IMAGE",
             "search_videos":"VIDEO", "read_webpage":"READ"}

def compact(value: Any, limit: int = 420) -> str:
    if value is None: return ""
    if isinstance(value, (dict, list)): value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return " ".join(str(value).split())[:limit]

def executable_url(value: Any) -> bool:
    if not isinstance(value, str): return False
    url = value.strip()
    if not url.startswith(("https://", "http://")) or any(c in url for c in "<> \t\r\n"): return False
    low = url.lower()
    return not any(x in low for x in ("example.org", "example.com", "example.net", ".invalid/", ".test/", "url_selected"))

def evidence_text(state: dict) -> str:
    parts = []
    for item in (state.get("evidence") or [])[:4]:
        if isinstance(item, dict):
            rendered = " ".join(str(item[k]) for k in ("id","kind","title","url","content","snippet") if item.get(k))
            if rendered: parts.append(rendered)
    ctx = state.get("retrieval_context")
    if isinstance(ctx, dict) and len(" ".join(parts)) < 80:
        for key in ("context","initial_query","observed_problem","candidate_results","retrieval_history","prior_steps"):
            if ctx.get(key): parts.append(f"{key}: {compact(ctx[key],220)}")
    return compact(" || ".join(parts),420)

def qa_pairs(text: str) -> list[tuple[str,str]]:
    for pattern in (r"(?is)^\s*Question:\s*(.*?)\s*\n\s*Answer:\s*(.+?)\s*$",
                    r"(?is)^\s*Q:\s*(.*?)\s+A:\s*(.+?)\s*$"):
        m = re.match(pattern,text)
        if m and all(x.strip() for x in m.groups()): return [(m.group(1).strip(),m.group(2).strip())]
    out=[]
    for m in re.finditer(r"(?im)^User:\s*(.+?)\s*\nAssistant:\s*(.+?)(?=\nUser:|\Z)",text,re.S):
        q,a=(x.strip() for x in m.groups())
        if q and a: out.append((q,a))
    return out

def build_task_training_sequences(texts: list[str], tokenizer, seq_len: int) -> tuple[list[list[int]],dict[str,Any]]:
    sequences=[]; counts=Counter()
    def add(kind, question, evidence, target):
        if not isinstance(target,str) or not target.strip(): return
        prompt=build_bounded_prompt(kind,question,evidence,tokenizer,max(1,seq_len-1))
        pids=tokenizer.encode(prompt).ids; tids=tokenizer.encode(target.strip()).ids
        room=seq_len+1-len(pids)
        if room>0 and tids:
            sequences.append(pids+tids[:room]); counts[kind]+=1
    for text in texts:
        if not isinstance(text,str) or not text.strip(): continue
        if text.lstrip().startswith("{"):
            try: obj=json.loads(text)
            except (ValueError,TypeError): obj={}
            if isinstance(obj,dict):
                state=obj.get("state") if isinstance(obj.get("state"),dict) else {}
                target=obj.get("target") if isinstance(obj.get("target"),dict) else {}
                question=state.get("question")
                if isinstance(question,str) and question.strip():
                    evidence=evidence_text(state); action=target.get("action")
                    payload=target.get("payload") if isinstance(target.get("payload"),dict) else {}
                    if action=="multi_step_retrieval":
                        for step in payload.get("steps",[]) if isinstance(payload.get("steps"),list) else []:
                            if isinstance(step,dict) and step.get("action") in SUPPORTED:
                                action=step["action"]; payload=step.get("input") if isinstance(step.get("input"),dict) else {}; break
                    if action in SUPPORTED:
                        if action=="read_webpage":
                            url=payload.get("url")
                            if executable_url(url): add("query",question,evidence,"READ: "+url)
                        else:
                            query=payload.get("query") or payload.get("refined_query")
                            if isinstance(query,str) and len(query.strip())>=2:
                                add("query",question,evidence,SUPPORTED[action]+": "+query.strip())
                    elif action is None and obj.get("category") in ("answer_from_sufficient_context","abstain_when_unsupported","evidence_extraction_synthesis"):
                        add("query",question,evidence,"NONE")
                    category=obj.get("category")
                    if category=="answer_from_sufficient_context":
                        claim=target.get("supported_claim")
                        if isinstance(claim,str) and claim.strip(): add("answer",question,evidence,claim.strip())
                    elif category=="abstain_when_unsupported":
                        add("answer",question,evidence,"The supplied evidence is insufficient to verify this claim. I cannot responsibly give a precise answer without an identifiable, dated, relevant source and supporting evidence.")
        for question,answer in qa_pairs(text): add("answer",question,"",answer)
    audit={"task_sequences":len(sequences),"answer_target_sequences":counts["answer"],
           "query_target_sequences":counts["query"],
           "query_target_formats":["INTERNAL:","WEB:","IMAGE:","VIDEO:","READ:","NONE"],
           "max_sequence_tokens_before_eos":max((len(x) for x in sequences),default=0),
           "synthetic_placeholder_read_urls_excluded":True}
    return sequences,audit
