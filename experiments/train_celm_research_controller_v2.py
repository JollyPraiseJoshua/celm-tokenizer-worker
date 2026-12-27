#!/usr/bin/env python3
"""Fine-tune CELM on shared A: and QUERIES: targets using the same base weights."""
from __future__ import annotations
import hashlib,json,os,random,time,urllib.error
from pathlib import Path
from urllib.parse import urlencode,urlsplit
from urllib.request import Request,urlopen
import torch
from torch.utils.data import Dataset,DataLoader
from tokenizers import Tokenizer
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'experiments'))
from train_celm_neural_network import CELMTinyGPT
from celm_prompt_format import build_answer_prompt,build_query_prompt
DATASETS=('b44d6813-4ed9-4887-98cd-38cb918cf25a','6a9c0d73-9e30-5cc5-bc9e-1b0c7d8a4f11')
BASE=Path('model-artifact/celm-neural-network.pt'); TOKEN=Path('tokenizer-artifact/celm-tokenizer.json'); OUT=Path('celm-two-format-output')
TOKEN_SHA='580e2a8b97841922c546978ce81b73e3a02ac35ee7b543234371f6daf5438e09'; TOKEN_VERSION='celm-byte-bpe-0.3'; IGNORE=-100
EPOCHS=int(os.getenv('CELM_FORMAT_EPOCHS','3')); BATCH=int(os.getenv('CELM_FORMAT_BATCH_SIZE','8')); LR=float(os.getenv('CELM_FORMAT_LR','0.00001'))
def need(k):
 v=os.getenv(k,'').strip()
 if not v: raise RuntimeError('Missing '+k)
 return v
EXPECTED_ROWS_PER_DATASET = 50200
PAGE_SIZE = 100
TRANSIENT_HTTP = {429, 500, 502, 503, 504}

def pack_supervised_example(prompt, target_text, tok, seq, eos, pad):
 """Pack causal-LM labels so each target token is predicted by the prior input token."""
 prompt_ids = tok.encode(prompt).ids
 target_ids = tok.encode(target_text).ids + [eos]
 if not target_ids or len(target_ids) >= seq:
  return None
 prompt_ids = prompt_ids[-(seq - len(target_ids)):]
 input_ids = prompt_ids + target_ids
 # Position i predicts input_ids[i + 1]. The first target therefore
 # belongs at the final prompt position, not at its own input position.
 labels = [IGNORE] * (len(prompt_ids) - 1) + target_ids
 padding = seq - len(input_ids)
 input_ids += [pad] * padding
 labels += [IGNORE] * (padding + 1)
 if len(input_ids) != seq or len(labels) != seq:
  raise RuntimeError("Packed example has an invalid sequence length.")
 first_target_position = len(prompt_ids) - 1
 if labels[first_target_position] != target_ids[0]:
  raise RuntimeError("First target token is not aligned with the final prompt token.")
 if labels[:first_target_position] != [IGNORE] * first_target_position:
  raise RuntimeError("Prompt tokens must not contribute to supervised loss.")
 if labels[first_target_position:first_target_position + len(target_ids)] != target_ids:
  raise RuntimeError("Target tokens are not aligned with next-token prediction.")
 return input_ids, labels


def verify_target_alignment(tok, seq):
 """Fail before training if causal next-token supervision is misaligned."""
 sample_prompt = "CELM|Q: test question|E: test evidence|A:"
 sample_target = "A meaningful answer"
 packed = pack_supervised_example(sample_prompt, sample_target, tok, seq,
                                  tok.token_to_id("<|eos|>"), tok.token_to_id("<|pad|>"))
 if packed is None:
  raise RuntimeError("Alignment self-test sample unexpectedly exceeded context.")
 ids, labels = packed
 prompt_len = len(tok.encode(sample_prompt).ids)
 expected = tok.encode(sample_target).ids + [tok.token_to_id("<|eos|>")]
 start = prompt_len - 1
 if labels[start:start + len(expected)] != expected:
  raise RuntimeError("Causal target alignment self-test failed.")
 if labels[:start] != [IGNORE] * start:
  raise RuntimeError("Alignment self-test found prompt-token loss.")
 if labels[-1] != IGNORE:
  raise RuntimeError("Alignment self-test must ignore the final input position.")
 print("Causal next-token target alignment self-test passed.", flush=True)

def fetch_page(url, headers, offset, dataset_id):
 last_error = None
 for attempt in range(7):
  req = Request(url, headers=headers)
  try:
   with urlopen(req, timeout=90) as response:
    raw = response.read()
    content_range = response.headers.get('Content-Range', '')
   page = json.loads(raw.decode('utf-8'))
   if not isinstance(page, list):
    raise RuntimeError('Supabase page was not a JSON list')
   return page, content_range
  except urllib.error.HTTPError as exc:
   detail = exc.read().decode('utf-8', errors='replace')[:300]
   last_error = RuntimeError(f'Supabase HTTP {exc.code} for dataset {dataset_id} offset {offset}: {detail}')
   if exc.code not in TRANSIENT_HTTP:
    raise last_error from exc
  except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as exc:
   last_error = exc
  if attempt < 6:
   delay = min(60, 2 ** attempt)
   print(f'Retrying dataset {dataset_id} offset {offset} in {delay}s (attempt {attempt + 2}/7): {last_error}', flush=True)
   time.sleep(delay)
 raise RuntimeError(f'Could not fetch dataset {dataset_id} offset {offset} after retries: {last_error}')

def fetch_rows():
 base=need('SUPABASE_URL').rstrip('/')
 key=need('SUPABASE_SERVICE_ROLE_KEY')
 all_rows=[]
 seen_ids=set()
 for ds in DATASETS:
  last_id=None
  dataset_rows=0
  while True:
   params={'select':'id,dataset_id,text_content,review_status,quality_status,pretraining_split','dataset_id':'eq.'+ds,'review_status':'eq.approved','quality_status':'eq.passed','pretraining_split':'eq.train','order':'id.asc','limit':str(PAGE_SIZE)}
   if last_id is not None:
    params['id']='gt.'+last_id
   url=base+'/rest/v1/training_examples?'+urlencode(params)
   headers={'apikey':key,'Authorization':'Bearer '+key,'Accept-Profile':'celm','Accept':'application/json'}
   page, content_range=fetch_page(url,headers,dataset_rows,ds)
   if not page:
    break
   for row in page:
    row_id=str(row.get('id') or '')
    if not row_id:
     raise RuntimeError(f'Dataset {ds} returned a row without an id after cursor {last_id}')
    if row_id in seen_ids:
     raise RuntimeError(f'Duplicate training row id encountered: {row_id}')
    if row.get('dataset_id') != ds:
     raise RuntimeError(f'Unexpected dataset_id {row.get("dataset_id")} while fetching {ds}')
    if row.get('review_status') != 'approved' or row.get('quality_status') != 'passed':
     raise RuntimeError(f'Unexpected unapproved row returned: {row_id}')
    seen_ids.add(row_id)
   all_rows.extend(page)
   dataset_rows += len(page)
   last_id=str(page[-1]['id'])
   print(f'Dataset {ds}: fetched {dataset_rows}/{EXPECTED_ROWS_PER_DATASET}; last_id={last_id}',flush=True)
   if len(page)<PAGE_SIZE:
    break
  if dataset_rows != EXPECTED_ROWS_PER_DATASET:
   raise RuntimeError(f'Incomplete dataset {ds}: fetched {dataset_rows}, expected {EXPECTED_ROWS_PER_DATASET}. Training is blocked.')
 return all_rows

def build_examples(rows,tok,seq):
 examples=[]; counts={'answer':0,'query':0}; skipped={'malformed':0,'no_usable_target':0,'overlength':0}; seen=set()
 eos=tok.token_to_id('<|eos|>'); pad=tok.token_to_id('<|pad|>')
 if eos is None or pad is None: raise RuntimeError('Tokenizer special tokens missing')
 for row in rows:
  try: obj=json.loads(row['text_content'])
  except Exception: skipped['malformed']+=1; continue
  state=obj.get('state') or {}; target=obj.get('target') or {}; cat=obj.get('category',''); question=str(state.get('question') or '').strip()
  if not question: skipped['no_usable_target']+=1; continue
  evidence=''; mode=None; answer=''
  if cat=='answer_from_sufficient_context':
   ev=state.get('evidence') or []; evidence=' '.join(str(x.get('content','')) for x in ev if isinstance(x,dict))
   answer=str(target.get('supported_claim') or '').strip()
   if answer:
    mode='answer'; target_text=answer
    # Teach the query task to stop when supplied evidence already supports an answer.
    qprompt=build_query_prompt(question,evidence)
    packed_none=pack_supervised_example(qprompt,'NONE',tok,seq,eos,pad)
    if packed_none is not None:
     examples.append(packed_none); counts['query']+=1
    else:
     skipped['overlength']+=1
  else:
   ev=state.get('evidence') or []
   evidence=' '.join(str(x.get('content','')) for x in ev if isinstance(x,dict))
   payload=target.get('payload') or {}
   action=str(payload.get('action') or target.get('action') or '').lower()
   category_prefix={
    'internal_corpus_first':'INTERNAL: ',
    'query_refinement':'WEB: ',
    'web_search_execution':'WEB: ',
    'current_or_external_web':'WEB: ',
    'image_retrieval':'IMAGE: ',
    'video_retrieval':'VIDEO: ',
    'webpage_reading':'READ: ',
    'read_candidate_webpage':'READ: ',
   }
   action_prefix={
    'search_internal':'INTERNAL: ',
    'search_web':'WEB: ',
    'search_images':'IMAGE: ',
    'search_videos':'VIDEO: ',
    'read_webpage':'READ: ',
   }
   prefix=action_prefix.get(action) or category_prefix.get(cat)
   query_value=payload.get('url') if prefix=='READ: ' else payload.get('query')
   if query_value is None and prefix=='READ: ':
    query_value=payload.get('query')
   query=str(query_value or '').strip()
   if prefix=='READ: ':
    parsed=urlsplit(query)
    if parsed.scheme not in ('http','https') or not parsed.netloc:
     query=''
   if prefix and len(query)>=2:
    mode='query'; target_text=prefix+query
  if mode is None: skipped['no_usable_target']+=1; continue
  sig=hashlib.sha256((mode+'|'+question+'|'+target_text).encode()).hexdigest()
  if sig in seen: continue
  seen.add(sig); prompt=build_answer_prompt(question,evidence) if mode=='answer' else build_query_prompt(question,evidence)
  packed=pack_supervised_example(prompt,target_text,tok,seq,eos,pad)
  if packed is None: skipped['overlength']+=1; continue
  examples.append(packed); counts[mode]+=1
 if not counts['answer'] or not counts['query']: raise RuntimeError('Both formats require real targets: '+str(counts)+' '+str(skipped))
 return examples,counts,skipped
class Rows(Dataset):
 def __init__(self,rows): self.rows=rows
 def __len__(self): return len(self.rows)
 def __getitem__(self,i):
  x,y=self.rows[i]; return torch.tensor(x,dtype=torch.long),torch.tensor(y,dtype=torch.long)
def evaluate(model,loader):
 model.eval(); total=0.; n=0
 with torch.no_grad():
  for x,y in loader:
   z=model(x); loss=torch.nn.functional.cross_entropy(z.reshape(-1,z.size(-1)),y.reshape(-1),ignore_index=IGNORE,reduction='sum'); total+=float(loss); n+=int(y.ne(IGNORE).sum())
 return {'target_token_loss':total/max(n,1),'target_tokens':n}
def main():
 if not BASE.is_file() or not TOKEN.is_file(): raise RuntimeError('Base full-corpus checkpoint or tokenizer missing')
 if hashlib.sha256(TOKEN.read_bytes()).hexdigest()!=TOKEN_SHA: raise RuntimeError('Tokenizer SHA mismatch')
 tok=Tokenizer.from_file(str(TOKEN)); ckpt=torch.load(BASE,map_location='cpu',weights_only=True); cfg=ckpt['config']
 verify_target_alignment(tok,int(cfg['sequence_length']))
 if cfg.get('tokenizer_version')!=TOKEN_VERSION or cfg.get('tokenizer_sha256')!=TOKEN_SHA: raise RuntimeError('Base checkpoint/tokenizer mismatch')
 if tok.get_vocab_size()!=int(cfg['vocab_size']) or tok.token_to_id('<|pad|>')!=int(cfg['pad_token_id']) or tok.token_to_id('<|eos|>')!=int(cfg['eos_token_id']): raise RuntimeError('Tokenizer vocabulary/special token mismatch')
 rows=fetch_rows()
 if any(r.get('review_status')!='approved' or r.get('quality_status')!='passed' or r.get('pretraining_split')!='train' or r.get('dataset_id') not in DATASETS for r in rows): raise RuntimeError('Unapproved or unexpected row in training set')
 examples,counts,skipped=build_examples(rows,tok,int(cfg['sequence_length'])); random.Random(20261226).shuffle(examples)
 cut=int(len(examples)*.9); train,valid=examples[:cut],examples[cut:]
 if not train or not valid: raise RuntimeError('Insufficient examples for train/validation split')
 tl=DataLoader(Rows(train),batch_size=BATCH,shuffle=True); vl=DataLoader(Rows(valid),batch_size=BATCH)
 model=CELMTinyGPT(int(cfg['vocab_size']),int(cfg['sequence_length']),int(cfg['pad_token_id']),int(cfg['width']),int(cfg['layers']),int(cfg['heads'])); model.load_state_dict(ckpt['state_dict'],strict=True)
 opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01); initial=evaluate(model,vl); history=[]
 for epoch in range(1,EPOCHS+1):
  model.train(); total=0.; steps=0
  for x,y in tl:
   opt.zero_grad(set_to_none=True); z=model(x); loss=torch.nn.functional.cross_entropy(z.reshape(-1,z.size(-1)),y.reshape(-1),ignore_index=IGNORE)
   if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss')
   loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); total+=float(loss); steps+=1
  val=evaluate(model,vl); rec={'epoch':epoch,'mean_train_loss':total/max(steps,1),'validation':val}; history.append(rec); print(json.dumps(rec),flush=True)
 OUT.mkdir(exist_ok=True); dest=OUT/'celm-two-format-finetuned.pt'
 torch.save({'state_dict':model.state_dict(),'config':cfg,'training_mode':'shared_A_and_QUERIES_supervised_finetuning','tokenizer_version':TOKEN_VERSION,'tokenizer_sha256':TOKEN_SHA,'source_dataset_ids':list(DATASETS),'target_formats':['CELM|Q:...|E:...|A:','CELM|Q:...|E:...|QUERIES:'],'base_checkpoint_preserved':True,'held_out_evaluation_records_used':0},dest)
 report={'status':'completed','approved_rows_fetched':len(rows),'expected_approved_rows':EXPECTED_ROWS_PER_DATASET*len(DATASETS),'usable_examples':len(examples),'format_counts':counts,'skipped':skipped,'train_examples':len(train),'validation_examples':len(valid),'epochs':EPOCHS,'initial_validation':initial,'history':history,'checkpoint':str(dest),'base_checkpoint_preserved':True,'held_out_evaluation_records_used':0}
 (OUT/'training-report.json').write_text(json.dumps(report,indent=2)+'\\n'); print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__': main()