"""Full55046: frozen Choice/DPP/Kernel075, paired Base RNG, four audited controls."""
import argparse
import concurrent.futures as futures
import csv
import hashlib
import math
import os
from pathlib import Path
import random
import statistics
import time
import numpy as np
from prepare_jev_frozen_full20_v3 import ROOT,OUT,DATA,OLD,NEW,CHOICE,METHOD,BASELINES,PROFILE,read,rows,sha,save,text_key,stop
from choice_dpp_reference_rng import cuda_state_bytes,decode_cuda_state
from parameter_dpp_quality_floor import select
from choice_kernel_weights import compute
from kernel_weight_temperature import coefficients

LABELS=dict(base='Base',loraretriever='LoRARetriever',logo_norm='LoGo Norm',logo_entropy='LoGo Entropy',
 **{METHOD:'Jev Choice + floor DPP + Kernel Tw=.75'})
ALL=BASELINES+[METHOD]
CODE=['scripts/prepare_jev_frozen_full20_v3.py','scripts/jev_frozen_full20_choice.py',
 'scripts/run_jev_frozen_full20_v3.py','scripts/continue_jev_frozen_full20_v3.py',
 'tests/test_jev_frozen_full20_v3.py','configs/jev_frozen_full20_v3_experiment.json']

def verify():
 stop();p=read(OUT/'protocol.json')
 for n,h in p['source_sha256'].items():assert sha(ROOT/n)==h,n
 for n,h in p['files'].items():assert sha(OUT/n)==h,n
 return p

def prepare():
 if (OUT/'protocol.json').exists():return verify()
 from jev_frozen_full20_choice import verify as verify_api
 api=verify_api();prep=read(OUT/'preparation.json');assert prep['passed']
 p=read(DATA/'full20/protocol.json');deps=dict(api['source_sha256'])
 for n,h in read(ROOT/'reports/jev_choice_dpp_kernel_tw075_v1_freeze/manifest.json')['scientific_and_document_sha256'].items():
  assert sha(ROOT/n)==h,n;deps[n]=h
 for n in CODE:deps[n]=sha(ROOT/n)
 for n in ['api_protocol.json','preparation.json','mapping.json','requests.jsonl','baseline_sources.json','baseline_manifest.json','reference_rng.json']:
  deps[str((OUT/n).relative_to(ROOT))]=sha(OUT/n)
 profile=read(ROOT/PROFILE)
 p.update(version='jev-frozen-kernel075-full20-v3-v1',status='frozen_execution_ready',preparation_only=False,
  scope='User-authorized full55046 Jev final method with four completed baseline controls',
  methods=[METHOD],methods_not_yet_run=[METHOD],comparison_methods=ALL,selected='dynamic DPP k',
  selected_per_method={METHOD:'positive Choice support -> rho16 eta1 beta.95 DPP -> strictly positive Kernel075 weights'},
  routing='Exact old193 Choice; RouteB Parameter DPP; conditional Kernel novelty -> inclusion -> temperature.75; no Score/Noul',
  retrieval_indices_status='Only historical controls use their fixed indices; Jev uses no retrieval index',
  total_per_method=55046,total_generations=55046,formal_generations=55046,reused_baseline_generations=220184,
  method_profile=PROFILE,method_profile_sha256=sha(ROOT/PROFILE),weight_temperature=.75,rho=16.,eta=1.,beta=.95,
  score_calls=0,noul_calls=0,new_choice_unique_expected=53820,source_sha256=deps,
  files={n:sha(OUT/n) for n in ['mapping.json','requests.jsonl','baseline_sources.json','baseline_manifest.json','reference_rng.json']},
  rng='Per-request seed0 and exact original Base start offsets from each of two historical source streams; no shared RNG claim for other controls',
  aggregation='Original normalized first-line EM/QA first reference; equal subsets inside family; equal20 families',
  bootstrap='2000 within-task paired resamples, multinomial of loss/tie/win (exact resampling distribution); seed20261109; uncorrected comparisons',
  composition=profile['composition'],inference_image=profile['reproduction']['inference_image'],analysis_image=profile['reproduction']['analysis_image'],
  baseline_scope='Old16 + new4 cross-run baseline union; original complete streams preserved; not a rerun of a unified baseline20 stream',
  data_selection_bias='Replacement tasks were outcome-selected; contains historical1200 tuning requests; not wholly new independent holdout')
 for n in CODE:
  dest=OUT/'code_snapshot'/n;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/n).read_bytes())
 save(OUT/'protocol.json',p);return verify()

def assets():
 import torch
 p=verify();manifest=read(OUT/'baseline_manifest.json')['files']
 for n,h in manifest.items():assert sha(ROOT/n)==h,n
 refs=read(OUT/'reference_rng.json');cpu=torch.Generator().manual_seed(0).get_state();checked=0
 for r in [OLD,NEW]:
  cumulative=0;q=read(r/'protocol.json')
  for t in q['datasets']:
   rr=rows(r/'base'/t/'records.jsonl');cumulative+=sum(x['generated_tokens'] for x in rr)
   st=torch.load(r/'base'/t/'end_state.pt',map_location='cpu',weights_only=True)
   assert decode_cuda_state(st['cuda_rng'].tolist())==(0,4*cumulative),(r,t)
   assert torch.equal(st['cpu_rng'],cpu),(r,t)
   assert refs['source_boundaries'][str(r.relative_to(ROOT))+':'+t]==4*cumulative
   checked+=1
 save(OUT/'reference_rng_cpu.json',dict(cpu_rng_state=cpu.tolist(),seed=0))
 save(OUT/'assets_audit.json',dict(passed=True,base_reference_boundaries=checked,baseline_hashes_checked=len(manifest),
  cpu_reference_sha256=sha(OUT/'reference_rng_cpu.json'),protocol_sha256=sha(OUT/'protocol.json')))

def choose_and_weight(probabilities,K,ids):
 s=select(probabilities,K,ids,beta=.95)
 result=compute(probabilities,K,ids,s['indices'],'kernel')
 result['weights']=coefficients(result['conditional_novelty'],result['weights'],.75)
 result.update(algorithm_version='choice-dpp-kernel-weight-temperature-v1',weight_temperature=.75,method_version='jev-choice-dpp-kernel-tw075-v1',
  selection_logdet=s['logdet'],selection_algorithm='forward Cholesky + strict add/delete/1-swap',
  weighting='softmax(log(nu/(1+nu))/.75)',choice_key=None)
 return result

def routing():
 from jev_frozen_full20_choice import verify as verify_api,cached_choice
 p=verify();api=verify_api();assert read(OUT/'choice_audit.json')['passed']
 K=np.load(ROOT/'reports/parameter_dpp_v1/parameter_kernel.npy');ids=[x['expert_id'] for x in read(ROOT/'reports/parameter_dpp_v1/adapter_registry.json')]
 jobs=rows(OUT/'unique_choice_inputs.jsonl');started=time.time();completed=0;protocol_hash=sha(OUT/'protocol.json')
 (OUT/'selection_cache').mkdir(exist_ok=True)
 def work(j):
  stop();key=j['choice_key'];f=OUT/'selection_cache'/(key+'.json')
  if f.exists():
   d=read(f);assert d['protocol_sha256']==protocol_hash;return
  c=cached_choice(j,api);assert c is not None
  m=choose_and_weight(c['probabilities'],K,ids);m['choice_key']=key
  save(f,dict(protocol_sha256=protocol_hash,mixture=m))
 with futures.ThreadPoolExecutor(max_workers=4) as pool:
  # Bounded submission avoids holding tens of thousands of Future objects.
  for start in range(0,len(jobs),128):
   list(pool.map(work,jobs[start:start+128]));completed+=len(jobs[start:start+128])
   save(OUT/'routing_status.json',dict(complete=False,completed_unique=completed,expected_unique=55020,elapsed_seconds=time.time()-started))
 requests=rows(OUT/'requests.jsonl');mixtures={};cache={};manifest={}
 for req in requests:
  key=text_key(req['request'])
  if key not in cache:
   path=OUT/'selection_cache'/(key+'.json');cache[key]=read(path)['mixture'];manifest[str(path.relative_to(OUT))]=sha(path)
  mixtures[req['request_id']]=cache[key]
 assert len(mixtures)==55046
 save(OUT/'mixtures.json',mixtures);save(OUT/'routing_manifest.json',dict(files=manifest))
 save(OUT/'routing_status.json',dict(complete=True,completed_unique=55020,requests=55046,elapsed_seconds=time.time()-started))

def audit_routing():
 from jev_frozen_full20_choice import verify as verify_api,cached_choice
 p=verify();api=verify_api();assert read(OUT/'choice_audit.json')['passed']
 K=np.load(ROOT/'reports/parameter_dpp_v1/parameter_kernel.npy');mix=read(OUT/'mixtures.json');memo={};members=0;maxerr=0.
 reference=read(ROOT/'reports/kernel_weight_t075_1200_crn/mixtures.json')
 oldreq=read(CHOICE/'requests.json');old={text_key(r['request']):reference[r['request_id']] for r in oldreq};reused=0
 for req in rows(OUT/'requests.jsonl'):
  m=mix[req['request_id']];ix=m['indices'];key=text_key(req['request']);assert m['choice_key']==key
  assert m['k']==len(ix)==len(set(ix)) and min(m['weights'])>0 and math.isclose(sum(m['weights']),1.,abs_tol=1e-12)
  subset=tuple(ix)
  if subset not in memo:
   sub=K[np.ix_(ix,ix)];v=[]
   for j in range(len(ix)):
    other=[i for i in range(len(ix)) if i!=j]
    v.append(float(sub[j,j]-sub[j,other]@np.linalg.solve(sub[np.ix_(other,other)],sub[other,j])) if other else float(sub[j,j]))
   z=np.log(np.array(v)/(1+np.array(v)))/.75;w=np.exp(z-np.logaddexp.reduce(z));memo[subset]=(v,w)
  v,w=memo[subset];maxerr=max(maxerr,float(np.max(np.abs(w-m['weights']))))
  assert np.allclose(v,m['conditional_novelty'],atol=1e-12,rtol=1e-11) and np.allclose(w,m['weights'],atol=1e-12,rtol=1e-11)
  if key in old:
   assert ix==old[key]['indices'] and m['weights']==old[key]['weights'];reused+=1
  members+=m['k']
 assert reused==1203
 manifest=read(OUT/'routing_manifest.json')
 for n,h in manifest['files'].items():assert sha(OUT/n)==h,n
 save(OUT/'routing_audit.json',dict(passed=True,requests=55046,members=members,reused_reference_matches=reused,
  distinct_selected_sets=len(memo),max_independent_weight_error=maxerr,mixtures_sha256=sha(OUT/'mixtures.json'),
  routing_manifest_sha256=sha(OUT/'routing_manifest.json'),k_mean=members/55046,k_min=min(m['k'] for m in mix.values()),
  k_max=max(m['k'] for m in mix.values()),protocol_sha256=sha(OUT/'protocol.json')))

def evaluator(out,runtime):
 from run_logo_baselines_v2 import Evaluation
 from jev_replaced20_scoring import SCORER
 import torch
 class Eval(Evaluation):
  def __init__(self):
   super().__init__(out,METHOD,runtime=runtime,scorer=SCORER)
   self.mapping=read(OUT/'mapping.json');self.mix=read(OUT/'mixtures.json');self.refs=read(OUT/'reference_rng.json')['requests']
   self.cpu=torch.tensor(read(OUT/'reference_rng_cpu.json')['cpu_rng_state'],dtype=torch.uint8)
  def retrieve(self,dataset,index):
   m=self.mix[self.mapping[dataset][index]];return m['indices'],m['weights'],[]
  def predict(self,row,index):
   stop();rid=self.mapping[row['_dataset']][index];ref=self.refs[rid]
   torch.set_rng_state(self.cpu);torch.cuda.set_rng_state(torch.tensor(cuda_state_bytes(0,ref['start_offset']),dtype=torch.uint8))
   r=super().predict(row,index);seed,end=decode_cuda_state(torch.cuda.get_rng_state().tolist())
   assert seed==0 and end==ref['start_offset']+4*r['generated_tokens'] and torch.equal(torch.get_rng_state(),self.cpu)
   runtime.check_activation(r['indices'],r['weights'])
   r.update(request_id=rid,rng_reference_method='base',rng_reference_root=ref['reference_root'],rng_seed=0,
    rng_start_offset=ref['start_offset'],rng_end_offset=end)
   return r
 return Eval()

def adapt():
 from logo193_bf16_runtime import Runtime193
 from test_jev_semantic_gpu import check_packing
 import run_kernel_weight_temperature1200 as reference
 p=verify();assert read(OUT/'assets_audit.json')['passed'];runtime=Runtime193();reference.configure(.75)
 mixes=read(reference.OUT/'mixtures.json');extreme=max(mixes.values(),key=lambda m:m['k'])
 packing=check_packing(runtime,extreme['indices'],extreme['weights']);runtime.activate([])
 model=reference.evaluator(reference.OUT,runtime);model.reset();n=0
 for task in ['adversarial_qa.dbert','duorc.ParaphraseRC','bbh.causal_judgement','bbh.word_sorting']:
  q=read(reference.OUT/'protocol.json');data=rows(ROOT/q['data_root']/Path(*task.split('.',1))/'test.jsonl')
  rr=rows(reference.OUT/reference.METHOD/task/'records.jsonl')
  for i in [0,17]:
   r=model.predict(dict(data[i],_dataset=task),i)
   for k in ['output_tokens','prediction','score','indices','weights','input_ids_sha256']:assert r[k]==rr[i][k],(task,i,k)
   n+=1
 save(OUT/'adaptation_passed.json',dict(passed=True,generations=n,old_frozen_tw075_tokens_identical=True,packing=packing,
  physical_gpu=int(os.environ['JEV_PHYSICAL_GPU']),protocol_sha256=sha(OUT/'protocol.json')))

def preflight():
 import torch
 from logo193_bf16_runtime import Runtime193
 from test_jev_semantic_gpu import check_packing
 p=verify();assert read(OUT/'routing_audit.json')['passed'] and read(OUT/'adaptation_passed.json')['passed']
 assert sha(OUT/'mixtures.json')==read(OUT/'routing_audit.json')['mixtures_sha256']
 runtime=Runtime193();assert runtime.model.generation_config.eos_token_id==128001
 mix=read(OUT/'mixtures.json');extreme=max(mix.values(),key=lambda m:m['k']);packing=check_packing(runtime,extreme['indices'],extreme['weights'])
 tasks=['adversarial_qa.dbert','dbpedia_14.dbpedia_14','bbh.logical_deduction_three_objects'];runtime.activate([])
 smoke=dict(p,smoke_only=True,datasets=tasks,samples={t:2 for t in tasks})
 full,resume=OUT/'preflight/uninterrupted',OUT/'preflight/resumed'
 for d in [full,resume]:save(d/'protocol.json',smoke)
 a=evaluator(full,runtime)
 for i,t in enumerate(tasks):assert a.evaluate(t,i)
 b=evaluator(resume,runtime)
 if not (resume/METHOD/tasks[0]/'complete.json').exists():
  assert not b.evaluate(tasks[0],0,stop_after=1)
  with (resume/METHOD/tasks[0]/'records.jsonl').open('ab') as f:f.write(b'UNCOMMITTED_BAD_TAIL\xff\n')
 torch.rand(7,device='cuda');torch.rand(7);random.random();np.random.rand(7);runtime.activate([])
 b=evaluator(resume,runtime)
 for i,t in enumerate(tasks):
  assert b.evaluate(t,i)
  ar,br=rows(full/METHOD/t/'records.jsonl'),rows(resume/METHOD/t/'records.jsonl')
  assert [{k:v for k,v in r.items() if k!='seconds'} for r in ar]==[{k:v for k,v in r.items() if k!='seconds'} for r in br]
  sa,sb=[torch.load(d/METHOD/t/'end_state.pt',map_location='cpu',weights_only=True) for d in [full,resume]]
  for k in ['cpu_rng','cuda_rng']:assert torch.equal(sa[k],sb[k])
  for k in ['active','numpy_rng','python_rng']:assert sa[k]==sb[k]
 save(OUT/'preflight/passed.json',dict(passed=True,generations=12,resume_full_tokens_and_rng_equal=True,bad_tail_recovered=True,
  base_isolation=True,max_new_selected_k=extreme['k'],packing=packing,physical_gpu=int(os.environ['JEV_PHYSICAL_GPU']),protocol_sha256=sha(OUT/'protocol.json')))

def run():
 from logo193_bf16_runtime import Runtime193
 p=verify();assert read(OUT/'preflight/passed.json')['passed']
 assert sha(OUT/'mixtures.json')==read(OUT/'routing_audit.json')['mixtures_sha256']
 runtime=Runtime193();assert runtime.model.generation_config.eos_token_id==128001
 save(OUT/METHOD/'environment.json',dict(physical_gpu=int(os.environ['JEV_PHYSICAL_GPU']),generation_config=runtime.model.generation_config.to_dict(),protocol_sha256=sha(OUT/'protocol.json')))
 model=evaluator(OUT,runtime)
 for i,t in enumerate(p['datasets']):assert model.evaluate(t,i)
 save(OUT/METHOD/'done.json',dict(complete=True,samples=55046,memory=runtime.memory(),protocol_sha256=sha(OUT/'protocol.json')))
 save(OUT/METHOD/'status.json',dict(status='complete',total_completed=55046,total_expected=55046,updated_unix=time.time()))

def gpu_chain():
 import gc
 for f in [preflight,run]:
  save(OUT/'gpu_chain_status.json',dict(stage=f.__name__,physical_gpu=int(os.environ['JEV_PHYSICAL_GPU']),updated_unix=time.time()))
  f();gc.collect()
 save(OUT/'gpu_chain_status.json',dict(stage='complete',updated_unix=time.time()))

def aggregate(values,p):
 family={f:statistics.mean(float(np.mean(values[t])) for t in p['datasets'] if p['families'][t]==f) for f in set(p['families'].values())}
 return dict(macro=statistics.mean(family.values()),same_source=statistics.mean(v for f,v in family.items() if not f.startswith('bbh.')),
  bbh=statistics.mean(v for f,v in family.items() if f.startswith('bbh.')),families=family)

def paired_delta(new,old,p):
 rng=np.random.default_rng(20261109);perfamily={};wins=losses=ties=0
 for t in p['datasets']:
  d=np.asarray(new[t])-np.asarray(old[t]);n=len(d);counts=[int(sum(d<0)),int(sum(d==0)),int(sum(d>0))]
  losses+=counts[0];ties+=counts[1];wins+=counts[2]
  drawn=rng.multinomial(n,np.asarray(counts)/n,size=2000);samples=(drawn[:,2]-drawn[:,0])/n
  perfamily.setdefault(p['families'][t],[]).append(samples)
 boot=np.mean([np.mean(v,axis=0) for v in perfamily.values()],axis=0)
 return dict(delta=aggregate(new,p)['macro']-aggregate(old,p)['macro'],ci95=np.quantile(boot,[.025,.975]).tolist(),wins=wins,ties=ties,losses=losses)

def csvwrite(path,items):
 with path.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)

def analyze():
 import torch
 from transformers import AutoTokenizer
 from jev_replaced20_scoring import score
 from logo193_topk_audit import validate_topk_with_ties
 p=verify();assert read(OUT/METHOD/'done.json')['complete'];tok=AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B',local_files_only=True)
 sources=read(OUT/'baseline_sources.json');mapping=read(OUT/'mapping.json');mix=read(OUT/'mixtures.json');refs=read(OUT/'reference_rng.json')['requests']
 arrays={m:{} for m in ALL};units=[];pairs={};count=0;dest=OUT/'comparison';dest.mkdir(exist_ok=True)
 with (dest/'request_scores.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=['method','task','family','request_id','index','em','all_alias','k']);writer.writeheader()
  for method in ALL:
   active=[] if not method.startswith('logo_') else list(range(193))
   for task in p['datasets']:
    root=OUT if method==METHOD else ROOT/sources[task];loc=root/method/task
    rr=rows(loc/'records.jsonl');meta=read(loc/'complete.json');data=rows(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl')
    assert len(rr)==len(data)==p['samples'][task] and sha(loc/'records.jsonl')==meta['records_sha256'] and sha(loc/'end_state.pt')==meta['end_state_sha256']
    assert meta['protocol_sha256']==sha(root/'protocol.json') and meta['input_sha256']==p['data_sha256'][task]
    q=read(root/'protocol.json');pos=q['datasets'].index(task)
    expected=sha(root/method/q['datasets'][pos-1]/'end_state.pt') if pos else None
    assert meta['predecessor_end_state_sha256']==expected
    # Each baseline source has its own original history. Check the first row
    # against its actual predecessor, including removed tasks in the old run.
    previous=list(range(193)) if method.startswith('logo_') else []
    if pos:
     prior=torch.load(root/method/q['datasets'][pos-1]/'end_state.pt',map_location='cpu',weights_only=True);previous=prior['active']
    vals=[]
    for i,(r,g) in enumerate(zip(rr,data)):
     rid=mapping[task][i];assert r['index']==i and r['probe_active' if method.startswith('logo_') else 'previous_active']==previous
     assert len(r['indices'])==len(set(r['indices']))==len(r['weights']) and all(math.isfinite(w) and w>=0 for w in r['weights'])
     if method==METHOD:
      assert r['indices']==mix[rid]['indices'] and r['weights']==mix[rid]['weights'] and r['request_id']==rid
      assert r['rng_seed']==0 and r['rng_start_offset']==refs[rid]['start_offset'] and r['rng_end_offset']==r['rng_start_offset']+4*r['generated_tokens']
     elif method=='base':assert r['indices']==r['weights']==[]
     elif method=='loraretriever':assert len(r['indices'])==20 and r['weights']==[.05]*20
     else:validate_topk_with_ties(r['routing_scores'],r['indices'],r['weights'],np.argsort(-np.asarray(r['routing_scores']),kind='stable')[:20].tolist())
     decoded=tok.decode(r['output_tokens'],skip_special_tokens=True).strip();sc=score(decoded,g['completion'],task)
     assert r['prediction']==sc['scored_text'] and r['score']==sc['primary']
     ids=np.asarray(tok.encode(g['context'],truncation=True,max_length=2048),dtype=np.int64)
     assert len(ids)==r['input_tokens'] and hashlib.sha256(ids.tobytes()).hexdigest()==r['input_ids_sha256']
     assert len(r['output_tokens'])==r['generated_tokens']<=256
     writer.writerow(dict(method=method,task=task,family=p['families'][task],request_id=rid,index=i,em=r['score'],all_alias=sc['all_alias_sensitivity'],k=len(r['indices'])))
     pr=pairs.setdefault(rid,dict(request_id=rid,task=task,family=p['families'][task],index=i));pr[method+'_em']=r['score']
     previous=r['indices'];vals.append(float(r['score']));count+=1
    assert math.isclose(statistics.mean(vals),meta['average'],abs_tol=1e-12)
    state=torch.load(loc/'end_state.pt',map_location='cpu',weights_only=True);assert state['active']==previous and state['method']==method
    arrays[method][task]=np.asarray(vals)
    units.append(dict(method=method,task=task,family=p['families'][task],n=len(vals),em=statistics.mean(vals),seconds=sum(r['seconds'] for r in rr)))
    save(OUT/'analysis_progress.json',dict(method=method,task=task,records=count,expected=275230,updated_unix=time.time()))
 assert count==275230
 totals={m:aggregate(v,p) for m,v in arrays.items()};old=read(ROOT/'reports/logo193_current20_v3_overview/summary.json')['macro_descriptive']
 for m in BASELINES:
  for a,b in [('macro','overview20'),('same_source','ordinary12'),('bbh','bbh8')]:assert abs(100*totals[m][a]-old[b][m])<1e-10
 comparisons={m:paired_delta(arrays[METHOD],arrays[m],p) for m in BASELINES}
 summary=dict(complete=True,methods=ALL,requests=55046,families=20,records_audited=count,totals=totals,comparisons=comparisons,
  new_formal_generations=55046,baseline_generations_reused=220184,method_version=read(ROOT/PROFILE)['version'],
  new_choice_calls=53820,score_calls=0,weight_temperature=.75,baseline_cross_run=True,single_seed=True,
  wholly_new_independent_holdout=False,protocol_sha256=sha(OUT/'protocol.json'))
 csvwrite(dest/'unit_scores.csv',units);csvwrite(dest/'paired_requests.csv',list(pairs.values()))
 csvwrite(dest/'family_scores.csv',[dict(family=f,**{m:totals[m]['families'][f] for m in ALL}) for f in sorted(totals[METHOD]['families'])])
 save(OUT/'summary.json',summary);report(summary);plot(summary)
 save(OUT/'completion_audit.json',dict(passed=True,records_redecoded_rescored=count,new_records=55046,baseline_results_unchanged=True,protocol_sha256=sha(OUT/'protocol.json')))

def report(s):
 lines=['# 最终冻结Jev：193池／全量v3 20家族','',
  '55046请求，原输入/原首行EM/QA首参考/原生BF16融合；rho16 eta1 beta.95，Kernel权重Tw=.75。',
  '四基线复用已审计old16+new4跨轮原始记录，按每条请求直接对齐。Jev采样起点与来源Base逐请求对齐；不声称其他三基线共同随机数或旧基线为统一新20流。',
  '1200历史开发请求及任务选择偏差仍存在，单seed；本轮不是完全未用过的独立holdout。','',
  '|方法|宏20 EM|同源12|BBH8|','|---|---:|---:|---:|']
 for m in ALL:
  t=s['totals'][m];lines.append(f"|{LABELS[m]}|{t['macro']:.2%}|{t['same_source']:.2%}|{t['bbh']:.2%}|")
 lines+=['','|Jev相对对照|宏EM差pp|配对95%区间pp|胜/平/负|','|---|---:|---|---|']
 for m,c in s['comparisons'].items():lines.append(f"|{LABELS[m]}|{100*c['delta']:+.4f}|[{100*c['ci95'][0]:+.4f},{100*c['ci95'][1]:+.4f}]|{c['wins']}/{c['ties']}/{c['losses']}|")
 lines+=['','任务内配对bootstrap2000次、seed20261109，多比较未校正；差值描述本次日志，不证明一般显著泛化。',
  'family_scores.csv为20家族对照，unit_scores.csv为120个方法/子集，request_scores.csv为275230行，paired_requests.csv为55046请求。']
 (OUT/'comparison/report.md').write_text('\n'.join(lines)+'\n')

def plot(s):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 cells=[[LABELS[m]]+[f"{100*s['totals'][m][k]:.2f}" for k in ['macro','same_source','bbh']] for m in ALL]
 fig,ax=plt.subplots(figsize=(13,4));ax.axis('off');tab=ax.table(cellText=cells,colLabels=['Method','Macro20 EM%','Source12','BBH8'],colWidths=[.55,.15,.15,.15],loc='center',cellLoc='center')
 tab.auto_set_font_size(False);tab.set_fontsize(10);tab.scale(1,2)
 for j in range(4):tab[(5,j)].set_facecolor('#f7dfbf')
 for ext in ['png','pdf']:fig.savefig(OUT/'comparison'/('result_table.'+ext),dpi=180,bbox_inches='tight')
 plt.close(fig)

def audit_final():
 """Independent target re-decode/score and RNG/checkpoint audit; old controls hashed."""
 import torch
 from transformers import AutoTokenizer
 from jev_replaced20_scoring import score
 p=verify();assert read(OUT/'completion_audit.json')['passed'];summary=read(OUT/'summary.json')
 tok=AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B',local_files_only=True)
 mixes=read(OUT/'mixtures.json');mapping=read(OUT/'mapping.json');refs=read(OUT/'reference_rng.json')['requests'];values={};count=0;previous=None;active=[]
 for t in p['datasets']:
  loc=OUT/METHOD/t;meta=read(loc/'complete.json');rr=rows(loc/'records.jsonl');data=rows(ROOT/p['data_root']/Path(*t.split('.',1))/'test.jsonl');vals=[]
  assert len(rr)==len(data)==p['samples'][t] and meta['predecessor_end_state_sha256']==previous
  assert meta['records_sha256']==sha(loc/'records.jsonl') and meta['end_state_sha256']==sha(loc/'end_state.pt');previous=meta['end_state_sha256']
  for i,(r,g) in enumerate(zip(rr,data)):
   rid=mapping[t][i];assert r['index']==i and r['previous_active']==active and r['request_id']==rid
   assert r['indices']==mixes[rid]['indices'] and r['weights']==mixes[rid]['weights']
   decoded=tok.decode(r['output_tokens'],skip_special_tokens=True).strip();sc=score(decoded,g['completion'],t)
   assert r['prediction']==sc['scored_text'] and r['score']==sc['primary']
   ids=np.asarray(tok.encode(g['context'],truncation=True,max_length=2048),dtype=np.int64)
   assert hashlib.sha256(ids.tobytes()).hexdigest()==r['input_ids_sha256'] and len(ids)==r['input_tokens']
   assert r['rng_start_offset']==refs[rid]['start_offset'] and r['rng_end_offset']==refs[rid]['start_offset']+4*len(r['output_tokens'])
   active=r['indices'];vals.append(float(sc['primary']));count+=1
  state=torch.load(loc/'end_state.pt',map_location='cpu',weights_only=True)
  assert state['active']==active and decode_cuda_state(state['cuda_rng'].tolist())==(0,rr[-1]['rng_end_offset'])
  assert state['cpu_rng'].tolist()==read(OUT/'reference_rng_cpu.json')['cpu_rng_state'];values[t]=np.asarray(vals)
 assert count==55046
 total=aggregate(values,p)
 for k in ['macro','same_source','bbh']:assert abs(total[k]-summary['totals'][METHOD][k])<1e-12
 for n,h in read(OUT/'baseline_manifest.json')['files'].items():assert sha(ROOT/n)==h,n
 for n,count in [('request_scores.csv',275230),('unit_scores.csv',120),('family_scores.csv',20),('paired_requests.csv',55046)]:
  with (OUT/'comparison'/n).open() as f:assert sum(1 for _ in csv.DictReader(f))==count
 save(OUT/'independent_completion_audit.json',dict(passed=True,new_records_independently_redecoded_rescored=55046,baseline_records_hash_verified=220184,
  recomputed_totals=total,protocol_sha256=sha(OUT/'protocol.json')))
 files=['summary.json','completion_audit.json','independent_completion_audit.json']
 files += [str(f.relative_to(OUT)) for f in (OUT/'comparison').iterdir() if f.is_file()]
 save(OUT/'delivery_audit.json',dict(passed=True,records=275230,requests=55046,methods=5,default_method_changed=False,
  chart_files_generated=True,chart_visual_review_pending=True,files={n:sha(OUT/n) for n in files}))
 doc=ROOT/'docs/jev_frozen_full20_v3_experiment.md'
 # The repo is mounted read-only in workers; delivery report lives in this run.
 (OUT/'final_report.md').write_bytes((OUT/'comparison/report.md').read_bytes())

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','assets','routing','audit_routing','adapt','preflight','run','gpu_chain','analyze','audit_final']);a=ap.parse_args();globals()[a.stage]()
