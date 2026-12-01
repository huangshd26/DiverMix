"""Five-method original-protocol comparison: direct Choice probabilities + mixture."""
import argparse,collections,copy,csv,hashlib,json,math,os,random,shutil,statistics,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/jev_choice_mixture1200';DATA=ROOT/'data/jev_benchmarks/replaced20_v3/subset1200';CHOICE=ROOT/'reports/jev_choice_replaced20_v2_openrouter1200'
METHODS=['base','loraretriever','logo_norm','logo_entropy','jev_choice_mixture']
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n');q.replace(p)
def rows(p):return [json.loads(l) for l in p.open() if l.strip()]
def stop():
 if (OUT/'stop_requested.json').exists():raise RuntimeError('Experiment stop requested')
def prepare():
 from jev_readme_cards import load_pool
 assert not (OUT/'protocol.json').exists();OUT.mkdir(parents=True,exist_ok=True);source=read(DATA/'protocol.json');assert source['version']=='jev-replaced20-v3'
 assert read(CHOICE/'independent_audit.json')['passed'];assert (CHOICE/'requests.json').read_bytes()==(DATA/'requests.json').read_bytes();cards,meta=load_pool(ROOT);pool=read(ROOT/'reports/logo193_12family_bbh8/pool.json');names=[e['asset_id'] for e in pool['experts']]
 assert len(cards)==193 and source['pool_sha256']==meta['pool_sha256'];mapping=read(DATA/'mapping.json');mixtures={};hashes={}
 for req in read(DATA/'requests.json'):
  rid=req['request_id'];f=CHOICE/'requests'/rid/'choice.json';d=read(f);probs=d['probabilities'];assert set(probs)==set(cards) and all(math.isfinite(v) and v>=0 for v in probs.values()) and math.isclose(sum(probs.values()),1,abs_tol=1e-10)
  ids=sorted(e for e,v in probs.items() if v>0);assert ids
  mixtures[rid]=dict(expert_ids=ids,indices=[meta['local_indices'][e] for e in ids],weights=[probs[e] for e in ids]);hashes[rid]=sha(f)
 save(OUT/'mixtures.json',mixtures)
 for n in ['requests.json','mapping.json']:shutil.copyfile(DATA/n,OUT/n)
 datahash={}
 for t in source['datasets']:
  src=DATA/'inputs'/Path(*t.split('.',1))/'test.jsonl';assert sha(src)==source['data_sha256'][t];dst=OUT/'inputs'/Path(*t.split('.',1))/'test.jsonl';dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst);datahash[t]=sha(dst)
 files=['scripts/run_jev_choice_mixture1200.py','scripts/continue_jev_choice_mixture1200.py','scripts/run_logo_baselines_v2.py','scripts/run_logo_v2_variants.py','scripts/run_logo193_new4_dbpedia2k_gpu2.py','scripts/jev_replaced20_scoring.py','scripts/logo193_scoring.py','scripts/logo193_bf16_runtime.py','scripts/logo_bf16_runtime.py','scripts/logo193_topk_audit.py','scripts/test_jev_semantic_gpu.py','scripts/build_logo_retrieval_indices.py','vendor/LoGo/utils/model.py','reports/logo193_12family_bbh8/pool.json','reports/logo193_amazon2k20_bf16/indices/centroids.npy','reports/logo193_amazon2k20_bf16/indices/samples.json','models/Llama-3.1-8B/generation_config.json','models/Llama-3.1-8B/tokenizer.json']
 p=dict(source);p.update(scope='Latest1200, five fresh independent method streams, direct frozenChoice probabilities with LoGo output mixture',methods=METHODS,data_root=str((OUT/'inputs').relative_to(ROOT)),retrieval_index_root=str((OUT/'indices').relative_to(ROOT)),data_sha256=datahash,total_per_method=1200,total_generations=6000,source_sha256={f:sha(ROOT/f) for f in files},choice_source_protocol_sha256=sha(CHOICE/'protocol.json'),choice_decision_sha256=hashes,files={n:sha(OUT/n) for n in ['mixtures.json','requests.json','mapping.json']},choice_policy='all193 original probabilities; drop exactlyzero computation only; no Top-k cutoff, threshold or renormalization; no groups or representative substitution',composition='Output-based mixture: base + sum_i p_i * native_scaling_i * B_i A_i h; rank concatenation, fusion=False; no cross terms',gpu_policy='PhysicalGPU1 only; existingGPU0/2 untouched',api_calls=0,noul_calls=0,score_calls=0,inference_image='sha256:29d592e813ac9739788f678c85e8da3344a784f5a661765adef061b672e78ecb',analysis_image='sha256:3383d8db9a3c51e397b09fc4f94ff76d6a74967b5c730bb319d94e12a97785f7',paper_evidence='reports/logo_reproduction/paper.txt section3.3',baseline_protocol='193Top20; originalLoGo initialall193 and priorTop20 unweighted; Retriever equal1/20; each method seed0 fresh continuous1200 RNG')
 save(OUT/'protocol.json',p)
 for f in files:
  dest=OUT/'code_snapshot'/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/f,dest)
 save(OUT/'input_audit.json',dict(passed=True,requests=1200,units=24,families=20,choice_request_bytes_equal=True,original_probabilities_unchanged=True,k_mean=statistics.mean(len(v['indices']) for v in mixtures.values()),k_max=max(len(v['indices']) for v in mixtures.values())))
 print('FROZEN6000 generations; no newAPI')
def verify():
 stop();p=read(OUT/'protocol.json')
 for f,h in p['source_sha256'].items():assert sha(ROOT/f)==h,f
 for f,h in p['files'].items():assert sha(OUT/f)==h,f
 for t,h in p['data_sha256'].items():assert sha(OUT/'inputs'/Path(*t.split('.',1))/'test.jsonl')==h,t
 return p
def helper():
 import run_logo193_new4_dbpedia2k_gpu2 as h
 p=verify();h.OUT=OUT;h.TASKS=p['datasets'];h.METHODS=METHODS;h.verify=verify;return h
def assets():helper().assets()
def encode(smoke=False):helper().encode(smoke)
def evaluation(out,method,runtime):
 import run_logo_baselines_v2 as base
 import run_logo_v2_variants as logo
 from jev_replaced20_scoring import SCORER
 class Eval(base.Evaluation):
  def __init__(self,*args,**kwargs):
   super().__init__(*args,**kwargs);self.mapping=read(OUT/'mapping.json');self.mixtures=read(OUT/'mixtures.json')
  def reset(self):
   super().reset()
   if self.method.startswith('logo_'):self.runtime.activate(list(range(193)))
  def retrieve(self,dataset,index):
   if self.method!='jev_choice_mixture':return super().retrieve(dataset,index)
   m=self.mixtures[self.mapping[dataset][index]];return m['indices'],m['weights'],[]
  def predict(self,row,index):
   stop()
   if self.method.startswith('logo_'):return logo.Evaluation.predict(self,row,index)
   return super().predict(row,index)
 return Eval(out,method,runtime=runtime,scorer=SCORER)
def preflight():
 import torch,numpy as np
 from logo193_bf16_runtime import Runtime193
 from test_jev_semantic_gpu import check_packing
 p=verify();assert read(OUT/'smoke_indices/status.json')['complete'];runtime=Runtime193();assert runtime.model.generation_config.eos_token_id==128001
 mixtures=read(OUT/'mixtures.json');extreme=max(mixtures.values(),key=lambda m:len(m['indices']));checks=[check_packing(runtime,extreme['indices'],extreme['weights'])]
 runtime.activate([]);runtime.check_activation([],[])
 tasks=['adversarial_qa.dbert','dbpedia_14.dbpedia_14','bbh.logical_deduction_three_objects']
 for method in METHODS:
  root=OUT/'preflight'/method
  if (root/'passed.json').exists():assert read(root/'passed.json')['protocol_sha256']==sha(OUT/'protocol.json');continue
  smoke=copy.deepcopy(p);smoke.update(smoke_only=True,datasets=tasks,samples={t:2 for t in tasks},retrieval_index_root=str((OUT/'smoke_indices').relative_to(ROOT)))
  full,resumed=root/'uninterrupted',root/'resumed'
  for path in [full,resumed]:save(path/'protocol.json',smoke)
  engine=evaluation(full,method,runtime)
  for i,t in enumerate(tasks):assert engine.evaluate(t,i)
  engine=evaluation(resumed,method,runtime)
  if not (resumed/method/tasks[0]/'complete.json').exists():
   assert not engine.evaluate(tasks[0],0,stop_after=1)
   with (resumed/method/tasks[0]/'records.jsonl').open('ab') as f:f.write(b'UNCOMMITTED_INVALID_TAIL\xff\n')
  torch.rand(7,device='cuda');torch.rand(7);np.random.rand(7);random.random();runtime.activate([]);engine=evaluation(resumed,method,runtime)
  for i,t in enumerate(tasks):
   assert engine.evaluate(t,i);a=rows(full/method/t/'records.jsonl');b=rows(resumed/method/t/'records.jsonl');assert [{k:v for k,v in r.items() if k!='seconds'} for r in a]==[{k:v for k,v in r.items() if k!='seconds'} for r in b]
   x=torch.load(full/method/t/'end_state.pt',map_location='cpu',weights_only=True);y=torch.load(resumed/method/t/'end_state.pt',map_location='cpu',weights_only=True)
   assert torch.equal(x['cpu_rng'],y['cpu_rng']) and torch.equal(x['cuda_rng'],y['cuda_rng']);assert x['active']==y['active'] and x['numpy_rng']==y['numpy_rng'] and x['python_rng']==y['python_rng']
  save(root/'passed.json',dict(passed=True,protocol_sha256=sha(OUT/'protocol.json'),generations=12))
 save(OUT/'preflight/passed.json',dict(passed=True,methods=METHODS,real_gpu_generations=60,packing=checks,base_isolation=True,protocol_sha256=sha(OUT/'protocol.json')))
def run(method):
 from logo193_bf16_runtime import Runtime193
 p=verify();assert method in METHODS and read(OUT/'preflight/passed.json')['passed']
 if (OUT/method/'done.json').exists():return
 if method=='loraretriever':
  assert read(OUT/'indices/status.json')['complete']
  for t in p['datasets']:
   m=read(OUT/'indices'/(t+'.json'));assert m['input_sha256']==p['data_sha256'][t] and m['sha256']==sha(OUT/'indices'/(t+'.npy'))
 runtime=Runtime193();assert runtime.model.generation_config.eos_token_id==128001
 save(OUT/method/'environment.json',dict(generation_config=runtime.model.generation_config.to_dict(),physical_gpu=1,protocol_sha256=sha(OUT/'protocol.json')))
 engine=evaluation(OUT,method,runtime)
 for i,t in enumerate(p['datasets']):assert engine.evaluate(t,i)
 save(OUT/method/'done.json',dict(complete=True,samples=1200,protocol_sha256=sha(OUT/'protocol.json'),memory=runtime.memory()))
def analyze():
 import numpy as np,torch
 from transformers import AutoTokenizer
 from logo193_topk_audit import validate_topk_with_ties
 from jev_replaced20_scoring import score
 p=verify();tok=AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B',local_files_only=True);centroids=np.load(OUT/'indices/centroids.npy');mixtures=read(OUT/'mixtures.json');mapping=read(OUT/'mapping.json');units=[];arrays={};ties=collections.Counter();audited=0
 for method in METHODS:
  assert read(OUT/method/'done.json')['complete'];prev=None;active=list(range(193)) if method.startswith('logo_') else [];arrays[method]=[]
  for t in p['datasets']:
   loc=OUT/method/t;meta=read(loc/'complete.json');records=rows(loc/'records.jsonl');gold=rows(OUT/'inputs'/Path(*t.split('.',1))/'test.jsonl');assert len(records)==len(gold)==50
   assert meta['protocol_sha256']==sha(OUT/'protocol.json') and meta['input_sha256']==p['data_sha256'][t] and meta['records_sha256']==sha(loc/'records.jsonl') and meta['end_state_sha256']==sha(loc/'end_state.pt') and meta['predecessor_end_state_sha256']==prev
   query=np.load(OUT/'indices'/(t+'.npy')) if method=='loraretriever' else None;alias=[]
   for i,(r,g) in enumerate(zip(records,gold)):
    assert r['index']==i and r['probe_active' if method.startswith('logo_') else 'previous_active']==active
    assert len(r['indices'])==len(set(r['indices'])) and len(r['indices'])==len(r['weights'])
    if method=='base':assert r['indices']==[] and r['weights']==[]
    elif method=='jev_choice_mixture':
     m=mixtures[mapping[t][i]];assert r['indices']==m['indices'] and r['weights']==m['weights'];assert math.isclose(sum(r['weights']),1,abs_tol=1e-10)
    elif method=='loraretriever':
     values=centroids@query[i];assert np.allclose(values,r['routing_scores'],atol=1e-6);assert torch.topk(torch.from_numpy(values),20).indices.tolist()==r['indices'] and r['weights']==[.05]*20
    else:
     assert len(r['indices'])==20;cpu=torch.topk(torch.tensor(r['routing_scores']),20).indices.tolist();d=validate_topk_with_ties(r['routing_scores'],r['indices'],r['weights'],cpu);ties[method]+=d['cpu_index_order_differs']
    text=tok.decode(r['output_tokens'],skip_special_tokens=True).strip();assert r['prediction']==(text.splitlines() or [''])[0];ids=np.asarray(tok.encode(g['context'],truncation=True,max_length=2048),dtype=np.int64)
    assert len(ids)==r['input_tokens'] and hashlib.sha256(ids.tobytes()).hexdigest()==r['input_ids_sha256'];assert len(r['output_tokens'])==r['generated_tokens']<=256
    scored=score(text,g['completion'],t);assert scored['primary']==r['score'];alias.append(scored['all_alias_sensitivity']);active=r['indices'];audited+=1
   assert math.isclose(statistics.mean(r['score'] for r in records),meta['average'],abs_tol=1e-12);prev=meta['end_state_sha256'];arrays[method].append([r['score'] for r in records])
   units.append(dict(method=method,task=t,family=p['families'][t],n=50,em=statistics.mean(r['score'] for r in records),all_alias_em=statistics.mean(alias),seconds=sum(r['seconds'] for r in records)))
  arrays[method]=np.array(arrays[method])
 assert audited==6000
 for rid,h in p['choice_decision_sha256'].items():assert sha(CHOICE/'requests'/rid/'choice.json')==h
 families=sorted(set(p['families'].values()));totals={};pairs={}
 def macro(a):return np.mean([np.mean([a[i] for i,t in enumerate(p['datasets']) if p['families'][t]==fam],axis=0) for fam in families],axis=0)
 rng=np.random.default_rng(20261103);draw=rng.integers(0,50,size=(24,2000,50))
 for method in METHODS:
  fam={f:statistics.mean(u['em'] for u in units if u['method']==method and u['family']==f) for f in families};totals[method]=dict(macro=statistics.mean(fam.values()),same_source=statistics.mean(v for f,v in fam.items() if not f.startswith('bbh.')),bbh=statistics.mean(v for f,v in fam.items() if f.startswith('bbh.')),families=fam)
  if method!='jev_choice_mixture':
   delta=arrays['jev_choice_mixture']-arrays[method];boot=np.take_along_axis(delta[:,None,:],draw,axis=2).mean(axis=2);pairs[method]=dict(delta=float(macro(delta.mean(axis=1))),ci95=np.quantile(macro(boot),[.025,.975]).tolist(),wins=int((delta>0).sum()),losses=int((delta<0).sum()),ties=int((delta==0).sum()),harm_macro=float(macro((delta<0).mean(axis=1))),harm_micro=float((delta<0).mean()))
 s=dict(complete=True,audit_passed=True,generations=6000,requests=1200,methods=METHODS,totals=totals,jev_comparisons=pairs,choice_k=dict(collections.Counter(len(m['indices']) for m in mixtures.values())),topk_ties=dict(ties),api_calls=0,noul_calls=0,score_calls=0,single_seed=True,scope=p['scope'])
 dest=OUT/'comparison';dest.mkdir(exist_ok=True)
 with (dest/'unit_scores.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(units[0]));w.writeheader();w.writerows(units)
 pretty=['Base','LoRARetriever','LoGo Norm','LoGo Entropy','Choice probability mixture'];table=['|方法|20家族宏EM|同源12|BBH8|','|---|---:|---:|---:|']
 for m,name in zip(METHODS,pretty):v=totals[m];table.append(f"|{name}|{v['macro']:.2%}|{v['same_source']:.2%}|{v['bbh']:.2%}|")
 lines=['# Choice概率直接mixture：1200请求五方法结果','','同一最新1200请求，五方法全新独立seed0连续流；193池、BF16生成/FP32LoGo路由、原始context、.6/.9/50、2048/256、首行EM。','']+table+['','|Choice mixture相对方法|宏EM差（百分点）|95%配对bootstrap区间|胜/平/负|','|---|---:|---|---|']
 for m,v in pairs.items():lines.append(f"|{m}|{100*v['delta']:+.2f}|{[round(100*x,2) for x in v['ci95']]}|{v['wins']}/{v['ties']}/{v['losses']}|")
 lines+=['','Jev使用全部正概率adapter及原p，没有Top20、阈值、重归一化、Noul或Score；融合是完整各BA输出加权和。LoGo/Retriever沿用其Top20选择和原权重。','', 'k分布：'+str(s['choice_k']),'','|家族|Base|Retriever|Norm|Entropy|Choice mixture|','|---|---:|---:|---:|---:|---:|']
 for fam in families:lines.append('|'+fam+'|'+'|'.join(f"{totals[m]['families'][fam]:.2%}" for m in METHODS)+'|')
 lines+=['','单seed；任务内配对bootstrap2000，不校正多重比较。任务替换存在开发选择偏差；不能保证方法优劣。QA主分首参考、全别名敏感性保留unit_scores.csv。Jev使用完整请求，生成/LoGo输入2048，Retriever512，信息处理范围不同。报告只复用固定Choice概率，不复用历史生成/RNG/LoGo状态，不把新4任务完整流拼成1200。']
 (dest/'report.md').write_text('\n'.join(lines)+'\n');(dest/'result_table.md').write_text('\n'.join(table)+'\n');save(OUT/'summary.json',s);save(OUT/'completion_audit.json',dict(passed=True,generations=6000,all_tokens_rescored=True,inputs_and_activation_weights=True,unchanged_choice_probabilities=True,checkpoint_chains=True,protocol_sha256=sha(OUT/'protocol.json')))
 try:
  import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
  cells=[[name]+[f'{totals[m][k]*100:.2f}' for k in ['macro','same_source','bbh']] for m,name in zip(METHODS,pretty)]
  fig,ax=plt.subplots(figsize=(10,3));ax.axis('off');tab=ax.table(cellText=cells,colLabels=['Method','Macro20 EM%','Source12','BBH8'],cellLoc='center',loc='center',colWidths=[.49,.17,.17,.17]);tab.auto_set_font_size(False);tab.set_fontsize(10);tab.scale(1,1.7)
  for ext in ['png','pdf']:fig.savefig(dest/('result_table.'+ext),dpi=200,bbox_inches='tight')
  plt.close(fig)
 except ImportError:pass
 print(json.dumps(s,indent=2))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','assets','encode','smoke_encode','preflight','run','analyze']);ap.add_argument('--method',choices=METHODS);a=ap.parse_args()
 if a.phase=='run':run(a.method)
 elif a.phase in ['encode','smoke_encode']:encode(a.phase=='smoke_encode')
 else:globals()[a.phase]()
