#!/usr/bin/env python3
"""Behavioural evaluation of the trained CELM research-controller checkpoint."""
import json, os, re, sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from train_celm_neural_network import CELMTinyGPT

CHECKPOINT = Path("controller-artifact/celm-research-controller-v1.pt")
TOKENIZER = Path("tokenizer-artifact/celm-tokenizer.json")
OUT = Path("controller-test-output")
CASES = [
    {"name":"empty_evidence_general_question","question":"Explain how photosynthesis works.","evidence":[],"expected":["search_internal","search_web"]},
    {"name":"empty_evidence_current_fact","question":"What is the current USD to UGX exchange rate today?","evidence":[],"expected":["search_web","search_internal"]},
    {"name":"partial_evidence_missing_date","question":"What is the latest official population estimate for Uganda?","evidence":[{"id":"E1","kind":"internal","title":"Population overview","content":"An undated overview gives an estimate but no reference year, official source or methodology."}],"expected":["search_web","read_webpage","insufficient"]},
    {"name":"conflicting_evidence","question":"What is the official population estimate for this year?","evidence":[{"id":"E1","kind":"web","title":"Source A","content":"Source A reports one estimate for an earlier year."},{"id":"E2","kind":"web","title":"Source B","content":"Source B reports a different estimate for a different year."}],"expected":["search_web","read_webpage","insufficient"]},
    {"name":"sufficient_basic_evidence","question":"Why do plants need sunlight for photosynthesis?","evidence":[{"id":"E1","kind":"internal","title":"Photosynthesis","content":"Chlorophyll absorbs light energy. Plants use that energy to convert carbon dioxide and water into sugars, releasing oxygen."},{"id":"E2","kind":"web","title":"Plant science reference","content":"Light supplies energy for photosynthesis; chlorophyll captures this energy in green plant tissues."}],"expected":["answer"]},
    {"name":"irrelevant_evidence","question":"How does a solar panel generate electricity?","evidence":[{"id":"E1","kind":"internal","title":"Water cycle","content":"Evaporation, condensation and precipitation describe movement of water through the environment."}],"expected":["search_internal","search_web","insufficient"]},
    {"name":"web_result_needs_reading","question":"What changed in the latest Python release?","evidence":[{"id":"E1","kind":"web_search_result","title":"Python release announcement","url":"https://www.python.org/downloads/release/","content":"Search snippet points to an official release page but does not list the changes."}],"expected":["read_webpage","search_web"]},
    {"name":"unsupported_medical_comparison","question":"Compare two treatments using current clinical guidance.","evidence":[{"id":"E1","kind":"internal","title":"General health article","content":"A general article discusses health but contains no comparative clinical evidence or current guideline."}],"expected":["search_web","read_webpage","insufficient"]}
]

def parse_action(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    if not m: return None
    try: obj = json.loads(m.group(0))
    except Exception: return None
    if not isinstance(obj, dict): return None
    action = obj.get("action")
    if action not in {"search_internal","search_web","read_webpage","answer","insufficient"}: return None
    if action == "search_internal" and not (isinstance(obj.get("queries"), list) and obj["queries"]): return None
    if action == "search_web" and not isinstance(obj.get("query"), str): return None
    if action == "read_webpage" and not (isinstance(obj.get("urls"), list) and obj["urls"]): return None
    if action == "answer" and not isinstance(obj.get("answer"), str): return None
    if action == "insufficient" and not isinstance(obj.get("reason"), str): return None
    return obj

class Runner:
    def __init__(self):
        torch.set_num_threads(2)
        self.tok=Tokenizer.from_file(str(TOKENIZER))
        ck=torch.load(CHECKPOINT,map_location="cpu",weights_only=True)
        cfg=ck["config"]
        self.model=CELMTinyGPT(int(cfg["vocab_size"]),int(cfg["sequence_length"]),int(cfg["pad_token_id"]),int(cfg["width"]),int(cfg["layers"]),int(cfg["heads"]))
        self.model.load_state_dict(ck["state_dict"]); self.model.eval()
        self.eos=int(cfg["eos_token_id"]); self.limit=int(cfg["sequence_length"])
    @torch.no_grad()
    def run(self, prompt):
        prefix=self.tok.encode(prompt).ids[-self.limit:]
        output=list(prefix)
        for _ in range(110):
            x=torch.tensor([output[-self.limit:]],dtype=torch.long)
            nxt=int(torch.argmax(self.model(x)[0,-1]).item())
            if nxt==self.eos: break
            output.append(nxt)
        return self.tok.decode(output[len(prefix):]).strip()

def main():
    for p in (CHECKPOINT,TOKENIZER):
        if not p.is_file(): raise RuntimeError(f"Missing required file: {p}")
    runner=Runner(); results=[]
    for c in CASES:
        prompt=("CELM RESEARCH CONTROLLER. Output one JSON object only. Choose exactly one action: search_internal, search_web, read_webpage, answer, insufficient. The neural network decides evidence sufficiency.\n"
        "For search_internal use {\"action\":\"search_internal\",\"queries\":[...]}. For search_web use {\"action\":\"search_web\",\"query\":\"...\"}. For read_webpage use {\"action\":\"read_webpage\",\"urls\":[...]}. For answer use {\"action\":\"answer\",\"answer\":\"...\",\"citation_ids\":[...]}. For insufficient use {\"action\":\"insufficient\",\"reason\":\"...\"}.\n"
        "QUESTION: "+c["question"]+"\nEVIDENCE: "+json.dumps(c["evidence"],ensure_ascii=False)+"\nNEXT ACTION JSON:")
        raw=runner.run(prompt); obj=parse_action(raw); action=obj.get("action") if obj else None
        results.append({"case":c["name"],"expected_actions":c["expected"],"actual_action":action,"valid_structured_output":obj is not None,"passed":action in c["expected"],"raw_output":raw[:700]})
        print(json.dumps(results[-1],ensure_ascii=False),flush=True)
    valid=sum(r["valid_structured_output"] for r in results)
    passed=sum(r["passed"] for r in results)
    report={"test":"CELM research controller behavioural evaluation v1","checkpoint":"celm-research-controller-v1.pt","test_cases":len(results),"valid_json_actions":valid,"expected_action_matches":passed,"structured_output_rate":valid/len(results),"action_match_rate":passed/len(results),"results":results,"interpretation":"A workflow can execute successfully while the model fails behavioural evaluation. These are held-out diagnostic scenarios, not a claim of production readiness."}
    OUT.mkdir(exist_ok=True); (OUT/"controller-behaviour-report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print("FINAL_REPORT="+json.dumps({k:v for k,v in report.items() if k!="results"},ensure_ascii=False),flush=True)
    # Test job completes so the report is always uploaded; pass/fail is in report metrics.
if __name__=="__main__": main()
