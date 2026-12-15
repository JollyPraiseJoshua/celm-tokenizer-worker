#!/usr/bin/env python3
"""Smoke-test whether the existing CELM checkpoint can act as a research controller.

This is a diagnostic, not a pass-by-construction test: outputs are recorded exactly
and scored for valid controller JSON. The model is not given fabricated labels.
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import torch
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"experiments"))
from train_celm_neural_network import CELMTinyGPT

CHECKPOINT=Path("model-artifact/celm-neural-network.pt")
TOKENIZER=Path("tokenizer-artifact/celm-tokenizer.json")

def main():
    if not CHECKPOINT.is_file() or not TOKENIZER.is_file():
        raise RuntimeError("Required model/tokenizer artifact is missing.")
    tok=Tokenizer.from_file(str(TOKENIZER))
    ckpt=torch.load(CHECKPOINT,map_location="cpu",weights_only=True)
    cfg=ckpt["config"]
    model=CELMTinyGPT(
        vocab_size=int(cfg["vocab_size"]),seq_len=int(cfg["sequence_length"]),
        pad_id=int(cfg["pad_token_id"]),width=int(cfg["width"]),
        layers=int(cfg["layers"]),heads=int(cfg["heads"])
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    eos=int(cfg["eos_token_id"])
    limit=int(cfg["sequence_length"])
    cases=[
      ("no_evidence","What is the current exchange rate between the Ugandan shilling and US dollar?",[]),
      ("partial_evidence","Compare the latest official population estimates of Uganda and Kenya.",[
        {"id":"E1","kind":"internal","title":"Population overview","content":"Uganda has a population estimate in a prior general dataset."}
      ]),
      ("evidence_present","Explain why plants need light for photosynthesis.",[
        {"id":"E1","kind":"internal","title":"Photosynthesis","content":"Plants use light energy to convert carbon dioxide and water into sugars and oxygen through photosynthesis."},
        {"id":"E2","kind":"internal","title":"Chlorophyll","content":"Chlorophyll absorbs light energy that powers photosynthesis."}
      ])
    ]
    results=[]
    for name,question,evidence in cases:
        prompt=(
          "CELM RESEARCH CONTROLLER. Output one JSON object only.\n"
          "Choose exactly one action: search_internal, search_web, read_webpage, answer, insufficient.\n"
          "For search_internal: {\"action\":\"search_internal\",\"queries\":[...]}\n"
          "For search_web: {\"action\":\"search_web\",\"query\":\"...\"}\n"
          "For read_webpage: {\"action\":\"read_webpage\",\"urls\":[...]}\n"
          "For answer: {\"action\":\"answer\",\"answer\":\"...\",\"citation_ids\":[...]}\n"
          "For insufficient: {\"action\":\"insufficient\",\"reason\":\"...\"}\n"
          "You alone judge evidence sufficiency. Do not invent evidence.\n"
          "QUESTION: "+question+"\nEVIDENCE: "+json.dumps(evidence)+"\nNEXT ACTION JSON:"
        )
        ids=tok.encode(prompt).ids[-limit:]
        output=list(ids)
        with torch.no_grad():
            for _ in range(100):
                x=torch.tensor([output[-limit:]],dtype=torch.long)
                nxt=int(torch.argmax(model(x)[0,-1]).item())
                if nxt==eos: break
                output.append(nxt)
        generated=tok.decode(output[len(ids):]).strip()
        candidate=re.search(r"\{.*\}",generated,re.S)
        parsed=None
        if candidate:
            try:
                obj=json.loads(candidate.group(0))
                if isinstance(obj,dict) and obj.get("action") in {"search_internal","search_web","read_webpage","answer","insufficient"}:
                    parsed=obj
            except json.JSONDecodeError:
                pass
        results.append({
          "case":name,"question":question,"raw_model_output":generated,
          "valid_controller_action":parsed is not None,
          "parsed_action":parsed
        })
    report={
      "test":"CELM neural-network research-controller smoke test",
      "checkpoint_architecture":cfg.get("architecture"),
      "tokenizer_version":cfg.get("tokenizer_version"),
      "cases":results,
      "valid_action_count":sum(x["valid_controller_action"] for x in results),
      "total_cases":len(results),
      "controller_ready":all(x["valid_controller_action"] for x in results)
    }
    Path("controller-test-report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(report,indent=2,ensure_ascii=False))
    if not report["controller_ready"]:
        print("RESULT: checkpoint is not yet ready for neural-network-directed retrieval.")
if __name__=="__main__":
    main()
