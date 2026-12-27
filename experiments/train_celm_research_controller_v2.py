#!/usr/bin/env python3
"""Full eligible-corpus fine-tuning on shared A: and QUERIES: targets."""
from __future__ import annotations
import hashlib, json, os, random, time, urllib.error
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
from train_celm_neural_network import CELMTinyGPT
from celm_training_formatter import format_row

DATASETS={
 'b44d6813-4ed9-4887-98cd-38cb918cf25a':50200,
 '6a9c0d73-9e30-5cc5-bc9e-1b0c7d8a4f11':50200,
 '05ed0fa6-6e6f-42ad-80d9-415c87abbc8f':22489,
 'c3a4d0a1-0f9c-4d65-8f23-9a8f6b3d2e71':15000,
 '2c970cf3-90cd-4f42-90c5-ee4800e4db12':15000,
 '7d1e6a83-7f4a-4f53-9c16-15000a000001':15000,
 'fbce740a-d6d5-450e-81d8-8a68bfa4a8e6':10000,
 'a8fe9d2a-768a-4a61-91b6-5e4c3bf27b98':9002,
 '13df9c14-bcde-455d-a417-8018031a5f18':603,
 'bb6ffa91-beeb-415e-ab5b-ec896dbd6eb6':200,
}
VALIDATION_ROWS={
 '05ed0fa6-6e6f-42ad-80d9-415c87abbc8f':2511,
 'a8fe9d2a-768a-4a61-91b6-5e4c3bf27b98':1002,
 '13df9c14-bcde-455d-a417-8018031a5f18':30,
}
EXPECTED_TRAIN_ROWS=sum(DATASETS.values())
EXPECTED_VALIDATION_ROWS=sum(VALIDATION_ROWS.values())
BASE=Path('model-artifact/celm-neural-network.pt')
TOKEN=Path('tokenizer-artifact/celm-tokenizer.json')
OUT=Path('celm-two-format-output')
TOKEN_SHA='580e2a8b97841922c546978ce81b73e3a02ac35ee7b543234371f6daf5438e09'
TOKEN_VERSION='celm-byte-bpe-0.3'
IGNORE=-100
EPOCHS=int(os.getenv('CELM_FORMAT_EPOCHS','3'))
BATCH=int(os.getenv('CELM_FORMAT_BATCH_SIZE','8'))
LR=float(os.getenv('CELM_FORMAT_LR','0.00001'))
PAGE_SIZE=100
TRANSIENT_HTTP={429,500,502,503,504}

def need(k):
 v=os.getenv(k,'').strip()
 if not v: raise RuntimeError('Missing '+k)
 return v

def pack_supervised_example(prompt,target_text,tok,seq,eos,pad):
 """Keep question and task marker; trim middle/evidence before sacrificing either."""
 prompt_ids=tok.encode(prompt).ids
 target_ids=tok.encode(target_text).ids+[eos]
 if not target_ids or len(target_ids)>seq-12:
  return None
 budget=seq-len(target_ids)
 if len(prompt_ids)>budget:
  marker=tok.encode('|QUERIES:' if prompt.endswith('|QUERIES:') else '|A:').ids
  if len(marker)>=budget:
   return None
  keep_head=max(1,budget-len(marker))
  prompt_ids=prompt_ids[:keep_head]+marker
 input_ids=prompt_ids+target_ids
 labels=[IGNORE]*max(0,len(prompt_ids)-1)+target_ids
 padding=seq-len(input_ids)
 input_ids += [pad]*padding
 labels += [IGNORE]*(padding+1)
 if len(input_ids)!=seq or len(labels)!=seq:
  raise RuntimeError('Invalid packed sequence length')
 start=len(prompt_ids)-1
 if labels[start:start+len(target_ids)]!=target_ids or labels[:start]!=[IGNORE]*start:
  raise RuntimeError('Causal target alignment failed')
 return input_ids,labels

def verify_target_alignment(tok,seq):
 prompt='CELM|Q: test question|E: test evidence|A:'
 packed=pack_supervised_example(prompt,'A meaningful answer',tok,seq,tok.token_to_id('<|eos|>'),tok.token_to_id('<|pad|>'))
 if packed is None: raise RuntimeError('Target alignment test unexpectedly exceeded context')
 ids,labels=packed
 expected=tok.encode('A meaningful answer').ids+[tok.token_to_id('<|eos|>')]
 start=len(tok.encode(prompt).ids)-1
 if labels[start:start+len(expected)]!=expected: raise RuntimeError('Causal target alignment self-test failed')
 print('Causal next-token target alignment self-test passed.',flush=True)

def fetch_page(url,headers,offset,ds,split):
 last=None
 for attempt in range(7):
  try:
   with urlopen(Request(url,headers=headers),timeout=90) as response:
    page=json.loads(response.read().decode('utf-8'))
   if not isinstance(page,list): raise RuntimeError('Supabase page was not a JSON list')
   return page
  except urllib.error.HTTPError as exc:
   detail=exc.read().decode('utf-8',errors='replace')[:300]
   last=RuntimeError(f'Supabase HTTP {exc.code} for {ds}/{split} offset {offset}: {detail}')
   if exc.code not in TRANSIENT_HTTP: raise last from exc
  except (urllib.error.URLError,TimeoutError,ConnectionError,json.JSONDecodeError) as exc:
   last=exc
  if attempt<6: time.sleep(min(60,2**attempt))
 raise RuntimeError(f'Could not fetch {ds}/{split}: {last}')

def fetch_split(split,expected):
 base=need('SUPABASE_URL').rstrip('/')
 key=need('SUPABASE_SERVICE_ROLE_KEY')
 rows=[]; seen=set()
 for ds,count in expected.items():
  last_id=None; fetched=0
  while True:
   params={'select':'id,dataset_id,text_content,review_status,quality_status,pretraining_split',
    'dataset_id':'eq.'+ds,'review_status':'eq.approved','quality_status':'eq.passed',
    'pretraining_split':'eq.'+split,'order':'id.asc','limit':str(PAGE_SIZE)}
   if last_id is not None: params['id']='gt.'+last_id
   url=base+'/rest/v1/training_examples?'+urlencode(params)
   headers={'apikey':key,'Authorization':'Bearer '+key,'Accept-Profile':'celm','Accept':'application/json'}
   page=fetch_page(url,headers,fetched,ds,split)
   if not page: break
   for row in page:
    rid=str(row.get('id') or '')
    if not rid or rid in seen: raise RuntimeError(f'Missing/duplicate row id in {ds}/{split}: {rid}')
    if row.get('dataset_id')!=ds or row.get('pretraining_split')!=split or row.get('review_status')!='approved' or row.get('quality_status')!='passed':
     raise RuntimeError('Unexpected row outside the approved split')
    seen.add(rid)
   rows.extend(page); fetched+=len(page); last_id=str(page[-1]['id'])
   print(f'{split} {ds}: {fetched}/{count}',flush=True)
   if len(page)<PAGE_SIZE: break
  if fetched!=count:
   raise RuntimeError(f'Incomplete {split} dataset {ds}: fetched {fetched}, expected {count}. Training blocked.')
 return rows

class TaskRows(Dataset):
 def __init__(self,items): self.items=items
 def __len__(self): return len(self.items)
 def __getitem__(self,i):
  x,y,mode=self.items[i]
  return torch.tensor(x,dtype=torch.long),torch.tensor(y,dtype=torch.long),torch.tensor(mode,dtype=torch.long)

def convert_rows(rows,tok,seq,split_name,require_both=True):
 packed=[]; record_audit={}; formats={'answer':0,'query':0}; reasons={}
 eos=tok.token_to_id('<|eos|>'); pad=tok.token_to_id('<|pad|>')
 for row in rows:
  ds=row['dataset_id']; rid=str(row['id'])
  tasks,reason=format_row(row,tok,seq)
  audit=record_audit.setdefault(ds,{'records':0,'answer_records':0,'query_records':0,'both_records':0,'neither_records':0,'reasons':{}})
  audit['records']+=1
  made=set()
  for task in tasks:
   mode=task['mode']
   if mode not in ('answer','query'): raise RuntimeError(f'Unknown task mode in {rid}: {mode}')
   item=pack_supervised_example(task['prompt'],task['target'],tok,seq,eos,pad)
   if item is None:
    reasons['overlength_target_or_prompt']=reasons.get('overlength_target_or_prompt',0)+1
    continue
   packed.append((item[0],item[1],0 if mode=='answer' else 1))
   formats[mode]+=1; made.add(mode)
  if 'answer' in made: audit['answer_records']+=1
  if 'query' in made: audit['query_records']+=1
  if made=={'answer','query'}: audit['both_records']+=1
  if not made:
   audit['neither_records']+=1
   audit['reasons'][reason]=audit['reasons'].get(reason,0)+1
  reasons[reason]=reasons.get(reason,0)+1
 if sum(x['records'] for x in record_audit.values())!=len(rows):
  raise RuntimeError(f'{split_name} row accounting mismatch')
 unformatted=sum(x['neither_records'] for x in record_audit.values())
 report={'source_records':len(rows),'format_examples':formats,'unformatted_records':unformatted,
  'record_audit':record_audit,'conversion_reasons':reasons}
 if unformatted:
  print(f'WARNING: {split_name} has {unformatted} records with no usable target; training will be blocked until reviewed.',flush=True)
 if not formats['answer']:
  print(f'WARNING: {split_name} has no answer examples.',flush=True)
 if require_both and not formats['query']:
  print(f'WARNING: {split_name} has no query examples.',flush=True)
 return packed,report

def evaluate(model,loader):
 model.eval(); sums={0:[0.,0],1:[0.,0]}
 with torch.no_grad():
  for x,y,modes in loader:
   logits=model(x)
   losses=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=IGNORE,reduction='none').reshape(y.shape)
   for mode in (0,1):
    mask=(modes==mode).unsqueeze(1)
    token_mask=y.ne(IGNORE)&mask
    sums[mode][0]+=float((losses*token_mask).sum())
    sums[mode][1]+=int(token_mask.sum())
 result={}
 for mode,name in ((0,'answer'),(1,'query')):
  result[name]={'target_token_loss':sums[mode][0]/max(1,sums[mode][1]),'target_tokens':sums[mode][1]}
 present=[v['target_token_loss'] for v in result.values() if v['target_tokens']]
 result['balanced_target_token_loss']=sum(present)/len(present) if present else None
 return result

def main():
 if not BASE.is_file() or not TOKEN.is_file(): raise RuntimeError('Base checkpoint or tokenizer missing')
 if hashlib.sha256(TOKEN.read_bytes()).hexdigest()!=TOKEN_SHA: raise RuntimeError('Tokenizer SHA mismatch')
 tok=Tokenizer.from_file(str(TOKEN))
 ckpt=torch.load(BASE,map_location='cpu',weights_only=True); cfg=ckpt['config']
 verify_target_alignment(tok,int(cfg['sequence_length']))
 if cfg.get('tokenizer_version')!=TOKEN_VERSION or cfg.get('tokenizer_sha256')!=TOKEN_SHA: raise RuntimeError('Base checkpoint/tokenizer mismatch')
 if tok.get_vocab_size()!=int(cfg['vocab_size']) or tok.token_to_id('<|pad|>')!=int(cfg['pad_token_id']) or tok.token_to_id('<|eos|>')!=int(cfg['eos_token_id']): raise RuntimeError('Tokenizer vocabulary/special token mismatch')
 train_rows=fetch_split('train',DATASETS)
 valid_rows=fetch_split('validation',VALIDATION_ROWS) if VALIDATION_ROWS else []
 train,train_audit=convert_rows(train_rows,tok,int(cfg['sequence_length']),'train',require_both=True)
 valid,valid_audit=convert_rows(valid_rows,tok,int(cfg['sequence_length']),'validation',require_both=False)
 OUT.mkdir(exist_ok=True)
 audit_report={'expected_approved_train_rows':EXPECTED_TRAIN_ROWS,'approved_train_rows_fetched':len(train_rows),
  'official_validation_rows_fetched':len(valid_rows),'train_conversion':train_audit,
  'validation_conversion':valid_audit,'held_out_evaluation_records_used':0}
 (OUT/'formatter-audit.json').write_text(json.dumps(audit_report,indent=2)+'\\n')
 print(json.dumps(audit_report,indent=2),flush=True)
 if os.getenv('CELM_FORMAT_AUDIT_ONLY','0').lower() in ('1','true','yes'):
  print('Formatter audit-only mode: training was not started.',flush=True)
  return
 if train_audit['unformatted_records'] or valid_audit['unformatted_records']:
  raise RuntimeError('Unformatted approved records remain; refusing to train until formatter coverage is complete.')
 if not train or not valid: raise RuntimeError('Train and official validation examples are both required')
 # Stable shuffle only; every converted example is visited each epoch. Loss is
 # averaged per format so a larger query dataset cannot swamp answer learning.
 random.Random(20261227).shuffle(train)
 tl=DataLoader(TaskRows(train),batch_size=BATCH,shuffle=True)
 vl=DataLoader(TaskRows(valid),batch_size=BATCH,shuffle=False)
 model=CELMTinyGPT(int(cfg['vocab_size']),int(cfg['sequence_length']),int(cfg['pad_token_id']),int(cfg['width']),int(cfg['layers']),int(cfg['heads']))
 model.load_state_dict(ckpt['state_dict'],strict=True)
 opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
 initial=evaluate(model,vl); history=[]
 for epoch in range(1,EPOCHS+1):
  model.train(); totals={0:[0.,0],1:[0.,0]}
  for x,y,modes in tl:
   opt.zero_grad(set_to_none=True); logits=model(x)
   losses=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=IGNORE,reduction='none').reshape(y.shape)
   per_mode=[]
   for mode in (0,1):
    mask=(modes==mode).unsqueeze(1)&y.ne(IGNORE)
    count=int(mask.sum())
    if count:
     per_mode.append((losses*mask).sum()/count)
     totals[mode][0]+=float((losses*mask).sum().detach()); totals[mode][1]+=count
   if not per_mode: continue
   loss=torch.stack(per_mode).mean()
   if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss')
   loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
  val=evaluate(model,vl)
  rec={'epoch':epoch,'answer_train_token_loss':totals[0][0]/max(1,totals[0][1]),
   'query_train_token_loss':totals[1][0]/max(1,totals[1][1]),'validation':val}
  history.append(rec); print(json.dumps(rec),flush=True)
 dest=OUT/'celm-two-format-finetuned.pt'
 torch.save({'state_dict':model.state_dict(),'config':cfg,
  'training_mode':'full_eligible_corpus_shared_A_and_QUERIES_supervised_finetuning',
  'tokenizer_version':TOKEN_VERSION,'tokenizer_sha256':TOKEN_SHA,
  'source_dataset_ids':list(DATASETS),
  'target_formats':['CELM|Q:...|E:...|A:','CELM|Q:...|E:...|QUERIES:'],
  'base_checkpoint_preserved':True,'held_out_evaluation_records_used':0,
  'training_source_rows':len(train_rows),'validation_source_rows':len(valid_rows)},dest)
 report={'status':'completed','expected_approved_train_rows':EXPECTED_TRAIN_ROWS,
  'approved_train_rows_fetched':len(train_rows),'official_validation_rows_fetched':len(valid_rows),
  'train_conversion':train_audit,'validation_conversion':valid_audit,
  'train_examples':len(train),'validation_examples':len(valid),'epochs':EPOCHS,
  'initial_validation':initial,'history':history,'checkpoint':str(dest),
  'base_checkpoint_preserved':True,'held_out_evaluation_records_used':0,
  'excluded_evaluation_dataset_id':'0179ee44-8de2-43c5-ba7a-9e3250e7fa5d'}
 (OUT/'training-report.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__': main()
