#!/usr/bin/env python3
"""Trace teacher-forced and free-running CELM v1 token generation; read-only."""
import json, os, random
from pathlib import Path
import torch
from tokenizers import Tokenizer
from train_celm_experimental_learning import load_rows, split_rows
from train_celm_neural_network import CELMTinyGPT
from celm_prompt_format import build_answer_prompt, build_controller_prompt, split_retrieval_prompt

TOK=Path("tokenizer-artifact/celm-tokenizer.json")
CKPT=Path("experimental-artifact/celm-experimental-checkpoint.pt")
OUT=Path("generation-trace-output")
TOP=8
MAX_STEPS=24

def main():
    torch.set_num_threads(2)
    tok=Tokenizer.from_file(str(TOK))
    ck=torch.load(CKPT,map_location="cpu",weights_only=True)
    cfg=ck["config"]
    model=CELMTinyGPT(int(cfg["vocab_size"]),int(cfg["sequence_length"]),int(cfg["pad_token_id"]),int(cfg["width"]),int(cfg["layers"]),int(cfg["heads"]))
    model.load_state_dict(ck["state_dict"],strict=True); model.eval()
    eos=int(cfg["eos_token_id"]); seq=int(cfg["sequence_length"])
    train,valid=split_rows(load_rows())
    retrieval_train=[r for r in train if r["category"]=="retrieval_decision"][:3]
    retrieval_valid=[r for r in valid if r["category"]=="retrieval_decision"][:2]
    qa_train=[r for r in train if r["category"]!="retrieval_decision"][:1]
    selected=retrieval_train+retrieval_valid+qa_train
    result={"status":"completed","read_only":True,"training_performed":False,"tokenizer_retrained":False,"supabase_accessed":False,"database_writes":False,"reserved_101_evaluation_records_accessed":False,
      "tokenizer":{"vocab_size":tok.get_vocab_size(),"special_ids":{s:tok.token_to_id(s) for s in ["<|pad|>","<|eos|>","<|bos|>","<|unk|>"]},
       "round_trip":[]}, "examples":[]}
    for s in ["{\"action\":\"search_internal\",\"queries\":[\"capital of France\"]}","CELM|Q:What is 6 times 8?|E:none|JSON:","CELM|Q:Explain photosynthesis.|A:"]:
        ids=tok.encode(s).ids; decoded=tok.decode(ids,skip_special_tokens=False)
        result["tokenizer"]["round_trip"].append({"input":s,"decoded":decoded,"passed":s==decoded,"ids":ids})
    with torch.no_grad():
      for row in selected:
        if row["category"]=="retrieval_decision":
          q,e=split_retrieval_prompt(row["prompt"]); prompt=build_controller_prompt(q,e,tok,seq-2)
        else: prompt=build_answer_prompt(row["prompt"])
        p=tok.encode(prompt).ids; target=tok.encode(row["completion"]).ids
        teacher=[]
        for i,tid in enumerate(target[:MAX_STEPS]):
          prefix=p+target[:i]
          logits=model(torch.tensor([prefix[-seq:]],dtype=torch.long))[0,-1].float()
          vals,idx=torch.topk(logits,k=TOP)
          teacher.append({"step":i,"expected_id":tid,"expected_piece":tok.decode([tid],skip_special_tokens=False),
            "expected_rank":int((logits>logits[tid]).sum())+1,"expected_probability":float(torch.softmax(logits,dim=-1)[tid]),
            "top":[{"id":int(j),"piece":tok.decode([int(j)],skip_special_tokens=False),"prob":float(torch.softmax(logits,dim=-1)[j])} for j in idx]})
        out=list(p); free=[]
        for i in range(MAX_STEPS):
          logits=model(torch.tensor([out[-seq:]],dtype=torch.long))[0,-1].float()
          nxt=int(logits.argmax())
          vals,idx=torch.topk(logits,k=TOP)
          free.append({"step":i,"chosen_id":nxt,"chosen_piece":tok.decode([nxt],skip_special_tokens=False),
            "matches_reference":i<len(target) and nxt==target[i],
            "top":[{"id":int(j),"piece":tok.decode([int(j)],skip_special_tokens=False),"logit":float(logits[j])} for j in idx]})
          if nxt==eos: break
          out.append(nxt)
        result["examples"].append({"id":row["id"],"category":row["category"],"prompt":prompt,
          "prompt_ids":p,"reference":row["completion"],"reference_ids":target,
          "teacher_forced_steps":teacher,"free_generation_steps":free,
          "free_text":tok.decode(out[len(p):],skip_special_tokens=False)})
    OUT.mkdir(exist_ok=True)
    (OUT/"celm-generation-trace-v1.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"status":"completed","examples":len(selected),"round_trip_all_passed":all(x["passed"] for x in result["tokenizer"]["round_trip"]),
      "report":"celm-generation-trace-v1.json","examples_summary":[{"id":x["id"],"free_text":x["free_text"],"teacher_first_rank":x["teacher_forced_steps"][0]["expected_rank"] if x["teacher_forced_steps"] else None,
      "teacher_first_five_ranks":[z["expected_rank"] for z in x["teacher_forced_steps"][:5]],"free_first_five_match":[z["matches_reference"] for z in x["free_generation_steps"][:5]]} for x in result["examples"]]},indent=2),flush=True)

if __name__=="__main__": main()
