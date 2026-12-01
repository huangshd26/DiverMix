"""Full-v3 Choice only: exact old question/cards, cache reuse, bounded API work."""
import argparse
import concurrent.futures as futures
import fcntl
from functools import lru_cache
import getpass
import json
import os
from pathlib import Path
import threading
import time
from prepare_jev_frozen_full20_v3 import ROOT,OUT,CHOICE,read,rows,sha,save,digest,text_key,stop
from jev_specific_choice import ask_choice
from jev_semantic_backend import JevBackend,ContextBudget

EXPECTED_MODEL='typesafe/jev-1.14-20261014'

def verify():
 p=read(OUT/'api_protocol.json')
 for n,h in p['source_sha256'].items():assert sha(ROOT/n)==h,n
 for n,h in p['files'].items():assert sha(OUT/n)==h,n
 return p

def freeze():
 if (OUT/'api_protocol.json').exists():return verify()
 prep=read(OUT/'preparation.json');assert prep['passed']
 sources=dict(prep['source_sha256'])
 for n in ['scripts/prepare_jev_frozen_full20_v3.py','scripts/jev_frozen_full20_choice.py',
           'scripts/jev_specific_choice.py','scripts/jev_semantic_backend.py','scripts/jev_semantic_router.py']:
  sources[n]=sha(ROOT/n)
 jobs=rows(OUT/'unique_choice_inputs.jsonl');budget=ContextBudget(ROOT/'models/Llama-3.1-8B/tokenizer.json')
 q=read(OUT/'question.json');assert q==read(CHOICE/'question.json')
 longest=max(jobs,key=lambda r:len(r['request'].encode()))
 # Exact proxy checks for the ten longest byte-length requests; all API calls
 # repeat an exact request-specific context check, never truncate/group.
 for job in sorted(jobs,key=lambda r:len(r['request'].encode()),reverse=True)[:10]:
  assert budget.fits({'request':job['request']},q),job['choice_key']
 files=['unique_choice_inputs.jsonl','question.json','choice_cards.json','imported_choice_index.json','preparation.json']
 p=dict(version='jev-frozen-full20-v3-choice-v1',method_version=prep['method_version'],requests=55046,
  unique_inputs=55020,new_successful_calls=53820,reused_unique=1200,workers=8,
  provider='OpenRouter',base_url='https://openrouter.ai/api',model='typesafe/jev-1.14',expected_actual_model=EXPECTED_MODEL,
  instructions='Exact original whole193 Choice; no Score/Noul; no grouping/truncation',
  api_fields='state.request + exact old193-option question only; no task/answer/generation',
  retries='SDK retries0; max2 retries for explicit ConnectionError/Timeout/429/502/503/504 only; persist attempts; unresolved billing possible',
  longest_choice_key=longest['choice_key'],longest_proxy_context=budget.measure({'request':longest['request']},q),
  files={n:sha(OUT/n) for n in files},source_sha256=sources)
 for n in sources:
  if n.startswith('scripts/'):
   dest=OUT/'api_code_snapshot'/n;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/n).read_bytes())
 save(OUT/'api_protocol.json',p);return verify()

class Backend(JevBackend):
 def ask(self,state,questions,phase):
  assert phase=='choice_whole_pool' and list(questions)==['order'] and len(questions['order']['criteria'])==193
  for attempt in range(3):
   try:return super().ask(state,questions,phase)
   except RuntimeError as e:
    if attempt==2 or not any(s in str(e) for s in ['ConnectionError','Timeout','429','502','503','504']):raise
    stop();time.sleep(2**(attempt+1))

@lru_cache(maxsize=1)
def imported_index():return read(OUT/'imported_choice_index.json')

@lru_cache(maxsize=1)
def protocol_hash():return sha(OUT/'api_protocol.json')

def cached_choice(job,p):
 key=job['choice_key'];f=OUT/'choice_cache'/key/'choice.json'
 if f.exists():
  d=read(f);assert d['api_protocol_sha256']==protocol_hash() and d['request_sha256']==digest(job['request'])
  assert d['actual_model']==EXPECTED_MODEL;return d
 imported=imported_index()
 if key in imported:return read(ROOT/imported[key]['choice_file'])
 return None

def run_api(credential_file=None,prompt_credential=False):
 from typesafe_sdk import TypeSafeClient,RetryPolicy
 p=verify();auth=read(OUT/'api_authorization.json')
 assert auth['approved'] and auth['new_unique_choice_calls']==53820 and auth['requests']==55046
 lock=(OUT/'choice.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if credential_file:
  path=Path(credential_file).expanduser();assert path.stat().st_mode&0o077==0,'Credential file must have mode600'
  key=path.read_text().strip()
 elif prompt_credential:key=getpass.getpass('OpenRouter credential (hidden, process memory only): ').strip()
 else:key=os.environ.get('OPENROUTER_API_KEY','').strip()
 assert key,'No credential available'
 cards=read(OUT/'choice_cards.json');jobs=rows(OUT/'unique_choice_inputs.jsonl');ph=sha(OUT/'api_protocol.json')
 imported=imported_index();pending=[j for j in jobs if j['choice_key'] not in imported and not (OUT/'choice_cache'/j['choice_key']/'choice.json').exists()]
 done=55020-len(pending);halt=threading.Event();errors=[];start=time.time()
 save(OUT/'choice_process.json',dict(pid=os.getpid(),started_unix=start))
 def status():save(OUT/'choice_status.json',dict(complete=done==55020 and not errors,completed_unique=done,expected_unique=55020,
  expected_new=53820,reused_unique=1200,errors=errors,updated_unix=time.time(),elapsed_seconds=time.time()-start))
 def work(job):
  stop()
  if halt.is_set():raise RuntimeError('No new API after another worker failed')
  cached=cached_choice(job,p)
  if cached:return cached
  dest=OUT/'choice_cache'/job['choice_key']
  with TypeSafeClient(api_key=key,base_url=p['base_url'],model=p['model'],timeout=90,retry=RetryPolicy(max_retries=0)) as client:
   b=Backend(client,dest/'calls',digest(dict(protocol=ph,choice_key=job['choice_key'])),ContextBudget(ROOT/'models/Llama-3.1-8B/tokenizer.json'),key)
   b.actual_model=EXPECTED_MODEL
   d=ask_choice(b,job['request'],cards);assert b.actual_model==EXPECTED_MODEL and len(b.references)==1
   d.update(api_protocol_sha256=ph,request_sha256=digest(job['request']),choice_key=job['choice_key'],
    actual_model=b.actual_model,call_signature=b.references[0]['signature'],stats=b.stats())
   save(dest/'choice.json',d);return d
 # Real longest new request gates bulk submission. A provider/model/budget error
 # stops here, before tens of thousands of calls can be submitted.
 if pending:
  probe=max(pending,key=lambda j:len(j['request'].encode()))
  try:
   work(probe);pending.remove(probe);done+=1
   save(OUT/'choice_preflight.json',dict(passed=True,choice_key=probe['choice_key'],actual_model=EXPECTED_MODEL))
  except Exception as e:
   errors.append(dict(choice_key=probe['choice_key'],error=str(e).replace(key,'[REDACTED]')));status()
   raise RuntimeError('Real Choice preflight failed; bulk not started') from None
  status()
 with futures.ThreadPoolExecutor(max_workers=8) as pool:
  iterator=iter(pending);active={}
  def submit():
   if halt.is_set():return
   job=next(iterator,None)
   if job is not None:active[pool.submit(work,job)]=job
  for _ in range(8):submit()
  while active:
   ready,_=futures.wait(active,return_when=futures.FIRST_COMPLETED)
   for f in ready:
    job=active.pop(f)
    try:f.result();done+=1
    except Exception as e:
     halt.set();errors.append(dict(choice_key=job['choice_key'],error=str(e).replace(key,'[REDACTED]')))
    status();print('CHOICE',done,'/55020 errors',len(errors),flush=True)
    submit()
 if errors or done!=55020:raise RuntimeError('Choice incomplete; successes cached; see redacted status')
 audit()

def audit():
 p=verify();cards=read(OUT/'choice_cards.json');q=read(OUT/'question.json');imported=imported_index()
 from jev_semantic_router import validate_response
 cost={};count=0
 for job in rows(OUT/'unique_choice_inputs.jsonl'):
  d=cached_choice(job,p);assert d and set(d['probabilities'])==set(cards)
  assert abs(sum(d['probabilities'].values())-1)<1e-10 and min(d['probabilities'].values())>=0
  path=ROOT/imported[job['choice_key']]['call_file'] if job['choice_key'] in imported else OUT/'choice_cache'/job['choice_key']/'calls'/(d['call_signature']+'.json')
  raw=read(path);assert raw['payload']==dict(state={'request':job['request']},questions=q)
  a=validate_response(raw['response'],q,EXPECTED_MODEL)['order'];assert a['probabilities']==d['probabilities']
  if job['choice_key'] not in imported:
   for k,v in d['stats'].items():
    if isinstance(v,(int,float)):cost[k]=cost.get(k,0)+v
  count+=1
 assert count==55020
 result=dict(passed=True,requests=55046,unique_inputs=count,new_choices=53820,reused_unique=1200,cost=cost,
  score_calls=0,actual_model=EXPECTED_MODEL,api_protocol_sha256=sha(OUT/'api_protocol.json'))
 save(OUT/'choice_audit.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['freeze','api','audit'])
 ap.add_argument('--credential-file');ap.add_argument('--prompt-credential',action='store_true');a=ap.parse_args()
 if a.stage=='api':run_api(a.credential_file,a.prompt_credential)
 else:globals()[a.stage]()
