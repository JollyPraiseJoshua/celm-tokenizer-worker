
#!/usr/bin/env python3
"""Qualitative unseen-question probe for the frozen CELM TinyGPT checkpoint."""
import json
from pathlib import Path
import torch
from torch import nn
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/"celm-artifact"
OUT=ROOT/"evaluation-output"
PAD_ID,EOS_ID=1,4

class TinyGPT(nn.Module):
    def __init__(self,vocab_size,seq_len,width=128,layers=2,heads=4):
        super().__init__()
        self.token=nn.Embedding(vocab_size,width,padding_idx=PAD_ID)
        self.position=nn.Embedding(seq_len,width)
        layer=nn.TransformerEncoderLayer(d_model=width,nhead=heads,
            dim_feedforward=width*4,dropout=0.1,batch_first=True,
            norm_first=True,activation="gelu")
        self.blocks=nn.TransformerEncoder(layer,num_layers=layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(width)
        self.head=nn.Linear(width,vocab_size,bias=False)
        self.head.weight=self.token.weight
    def forward(self,ids):
        length=ids.size(1)
        causal=torch.triu(torch.ones(length,length,device=ids.device,dtype=torch.bool),diagonal=1)
        padding=ids.eq(PAD_ID)
        x=self.token(ids)+self.position(torch.arange(length,device=ids.device))
        return self.head(self.norm(self.blocks(x,mask=causal,src_key_padding_mask=padding)))

def generate(model,tok,prompt,seq_len,max_new=80):
    ids=tok.encode(prompt).ids
    if not ids:return ""
    prefix=ids[-seq_len:]
    generated=list(prefix)
    with torch.no_grad():
        for _ in range(max_new):
            logits=model(torch.tensor([generated[-seq_len:]],dtype=torch.long))[0,-1]
            if not torch.isfinite(logits).all():raise RuntimeError("Non-finite logits.")
            nxt=int(torch.argmax(logits).item())
            if nxt==EOS_ID:break
            generated.append(nxt)
    return tok.decode(generated[len(prefix):]).strip()

def main():
    torch.set_num_threads(2)
    tok=Tokenizer.from_file(str(ART/"celm-tokenizer.json"))
    ckpt=torch.load(ART/"celm-tiny-lm.pt",map_location="cpu",weights_only=True)
    cfg=ckpt["config"]
    if cfg.get("vocab_size")!=tok.get_vocab_size():raise RuntimeError("Tokenizer/checkpoint vocabulary mismatch.")
    seq_len=int(cfg["sequence_length"])
    if cfg.get("pad_token_id")!=PAD_ID or cfg.get("eos_token_id")!=EOS_ID:raise RuntimeError("Special token mismatch.")
    model=TinyGPT(cfg["vocab_size"],seq_len,cfg["width"],cfg["layers"],cfg["heads"])
    model.load_state_dict(ckpt["state_dict"],strict=True);model.eval()
    questions=[
      ("materials_science","Why can shape-memory alloys return to a previous shape when heated?"),
      ("ecology","How can the disappearance of sea otters change a kelp forest?"),
      ("earth_science","Why can two nearby valleys receive very different amounts of rainfall?"),
      ("biology","How do mycorrhizal fungi help some plants obtain nutrients?"),
      ("engineering","Why are expansion joints used in long bridges?"),
      ("computer_science","What is a race condition, and how might two programs cause one?"),
      ("economics","Why can a price ceiling sometimes create a shortage?"),
      ("history_method","How can archaeologists infer what an ancient object was used for?"),
      ("mathematics","A rectangle's length is doubled and its width is halved. What happens to its area? Explain."),
      ("logic","A farmer must take a fox, a chicken, and grain across a river in a small boat. The boat carries the farmer and one item. How can the farmer transport all three safely?"),
      ("everyday_physics","Why does a wet cloth often feel cooler when air moves over it?"),
      ("unanswerable_exact_fact","What was the exact number of raindrops that fell on Kampala yesterday? Explain whether this can be determined.")
    ]
    results=[]
    for category,q in questions:
        prompt=f"Question: {q}\nAnswer:"
        answer=generate(model,tok,prompt,seq_len)
        row={"category":category,"question":q,"answer":answer,
             "answer_characters":len(answer),
             "repeated_word_ratio":round((len(answer.split())-len(set(answer.lower().split())))/max(1,len(answer.split())),4)}
        results.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    report={"experiment":"CELM unseen-question qualitative probe","checkpoint_workflow_run":50661341203,
      "question_count":len(results),"decoding":"greedy","max_new_tokens":80,"results":results,
      "limitations":["Questions were newly authored and are not from the training corpus by design, but corpus-wide overlap was not formally proven.",
       "No automatic factuality score is assigned; review answers against trusted references.",
       "This is inference only: model weights and Supabase data are not modified."]}
    (OUT/"unfamiliar-question-report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"status":"completed","questions":len(results)}),flush=True)
if __name__=="__main__":main()
