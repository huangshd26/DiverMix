"""Normalized Choice weights on the identical frozen DPP subsets; seven-method comparison."""
import argparse
import collections
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time
import numpy as np
from choice_dpp_r16_prob_routing import select

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'reports/jev_choice_mixture1200'
PARAM=ROOT/'reports/parameter_dpp_v1'
CHOICE=ROOT/'reports/jev_choice_replaced20_v2_openrouter1200'
EQUAL=ROOT/'reports/choice_dpp_r16_equal1200'
OUT=ROOT/'reports/choice_dpp_r16_prob1200'
EQUAL_METHOD='jev_choice_dpp_r16_e1_equal'
METHOD='jev_choice_dpp_r16_e1_prob'
BASELINES=['base','loraretriever','logo_norm','logo_entropy','jev_choice_mixture']
COMPARATORS=BASELINES+[EQUAL_METHOD]
ALL=COMPARATORS+[METHOD]
PRETTY=['Base','LoRARetriever','LoGo Norm','LoGo Entropy','Jev Choice probability mixture','Choice+DPP rho16 eta1 equal','Choice+DPP rho16 eta1 Choice-prob']
CODE=['scripts/choice_dpp_r16_routing.py','scripts/choice_dpp_r16_prob_routing.py',
      'scripts/run_choice_dpp_r16_prob1200.py','scripts/continue_choice_dpp_r16_prob1200.py',
      'scripts/audit_choice_dpp_r16_prob1200.py','tests/test_choice_dpp_r16_prob_routing.py',
      'scripts/parameter_dpp.py','scripts/parameter_dpp_refinement.py','scripts/run_logo_baselines_v2.py',
      'scripts/logo193_bf16_runtime.py','scripts/logo_bf16_runtime.py','scripts/test_jev_semantic_gpu.py',
      'scripts/jev_replaced20_scoring.py','scripts/logo193_scoring.py','scripts/logo_author_eval_protocol.py',
      'scripts/logo193_topk_audit.py','vendor/LoGo/utils/model.py']


def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def rows(p):
    with Path(p).open() as f:return [json.loads(line) for line in f if line.strip()]
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    with tmp.open('w') as f:
        json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(p)
def csvsave(p,values):
    with Path(p).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
def stop():
    if (OUT/'stop_requested.json').exists():raise RuntimeError('Own experiment stop requested')
def verify():
    stop();p=read(OUT/'protocol.json')
    for n,h in p['source_sha256'].items():assert sha(ROOT/n)==h,n
    for n,h in p['files'].items():assert sha(OUT/n)==h,n
    for n,h in read(OUT/'baseline_manifest.json')['files'].items():assert sha(SOURCE/n)==h,n
    for n,h in read(OUT/'equal_manifest.json')['files'].items():assert sha(EQUAL/n)==h,n
    for t,h in p['data_sha256'].items():assert sha(ROOT/p['data_root']/Path(*t.split('.',1))/'test.jsonl')==h,t
    return p


def prepare():
    if (OUT/'protocol.json').exists():verify();print('Already frozen');return
    OUT.mkdir(parents=True,exist_ok=True);source=read(SOURCE/'protocol.json');summary=read(SOURCE/'summary.json')
    assert summary['complete'] and read(SOURCE/'completion_audit.json')['passed']
    assert sha(SOURCE/'protocol.json')==read(SOURCE/'completion_audit.json')['protocol_sha256']
    assert source['methods']==BASELINES and source['total_per_method']==1200
    assert source['generation']==dict(input_max_tokens=2048,max_new_tokens=256,do_sample=True,temperature=.6,top_p=.9,top_k=50,eos_token_id=128001)
    expected=[(.3953333333333333,.4922222222222222,.25),(.5336666666666666,.5911111111111111,.4475),
              (.5176666666666667,.5744444444444444,.4325),(.5438333333333334,.5880555555555556,.4775),
              (.5518333333333333,.5997222222222223,.48)]
    for m,e in zip(BASELINES,expected):
        assert np.allclose([summary['totals'][m][k] for k in ['macro','same_source','bbh']],e,atol=1e-12,rtol=0)
    for name,h in source['source_sha256'].items():assert sha(ROOT/name)==h,name
    for name,h in source['files'].items():assert sha(SOURCE/name)==h,name
    assert read(CHOICE/'independent_audit.json')['passed']
    for rid,h in source['choice_decision_sha256'].items():assert sha(CHOICE/'requests'/rid/'choice.json')==h,rid
    param=read(PARAM/'protocol.json');registry=read(PARAM/'adapter_registry.json')
    assert sha(PARAM/'choices.json')==param['files']['choices.json']
    assert sha(PARAM/'parameter_kernel.npy')==read(PARAM/'generation_freeze.json')['kernel_sha256']
    pool=read(ROOT/'reports/logo193_12family_bbh8/pool.json')['experts']
    assert [e['expert_id'] for e in registry]==[e['expert_id'] for e in pool] and len(registry)==193
    K=np.load(PARAM/'parameter_kernel.npy');assert K.shape==(193,193)
    requests=read(SOURCE/'requests.json');mapping=read(SOURCE/'mapping.json');choices=read(PARAM/'choices.json')
    assert (SOURCE/'requests.json').read_bytes()==(CHOICE/'requests.json').read_bytes()==(PARAM/'requests.json').read_bytes()
    ids={r['request_id'] for r in requests};assert len(ids)==1200 and set(choices)==ids
    for r in requests:assert choices[r['request_id']]==read(CHOICE/'requests'/r['request_id']/'choice.json')['probabilities']
    baseline_files={}
    for name in ['protocol.json','summary.json','completion_audit.json','requests.json','mapping.json','mixtures.json']:
        baseline_files[name]=sha(SOURCE/name)
    for m in BASELINES:
        assert read(SOURCE/m/'done.json')['complete'];baseline_files[m+'/done.json']=sha(SOURCE/m/'done.json')
        previous=None
        for task in source['datasets']:
            loc=SOURCE/m/task;meta=read(loc/'complete.json')
            assert meta['protocol_sha256']==sha(SOURCE/'protocol.json') and meta['samples']==50
            assert meta['records_sha256']==sha(loc/'records.jsonl') and meta['end_state_sha256']==sha(loc/'end_state.pt')
            assert meta['predecessor_end_state_sha256']==previous;previous=meta['end_state_sha256']
            for n in ['complete.json','records.jsonl','end_state.pt']:baseline_files[m+'/'+task+'/'+n]=sha(loc/n)
    save(OUT/'baseline_manifest.json',dict(source=str(SOURCE.relative_to(ROOT)),files=baseline_files))
    equal_protocol=read(EQUAL/'protocol.json');equal_summary=read(EQUAL/'summary.json')
    assert equal_summary['complete'] and read(EQUAL/'completion_audit.json')['passed']
    assert read(EQUAL/'independent_completion_audit.json')['passed']
    assert sha(EQUAL/'protocol.json')==read(EQUAL/'completion_audit.json')['protocol_sha256']
    for n,h in equal_protocol['source_sha256'].items():assert sha(ROOT/n)==h,n
    for n,h in equal_protocol['files'].items():assert sha(EQUAL/n)==h,n
    assert (EQUAL/'requests.json').read_bytes()==(SOURCE/'requests.json').read_bytes()
    assert (EQUAL/'mapping.json').read_bytes()==(SOURCE/'mapping.json').read_bytes()
    equal_files={n:sha(EQUAL/n) for n in ['protocol.json','summary.json','completion_audit.json','independent_completion_audit.json','mixtures.json',EQUAL_METHOD+'/done.json']}
    previous=None
    for task in source['datasets']:
        loc=EQUAL/EQUAL_METHOD/task;meta=read(loc/'complete.json')
        assert meta['protocol_sha256']==sha(EQUAL/'protocol.json') and meta['samples']==50
        assert meta['records_sha256']==sha(loc/'records.jsonl') and meta['end_state_sha256']==sha(loc/'end_state.pt')
        assert meta['predecessor_end_state_sha256']==previous;previous=meta['end_state_sha256']
        for n in ['complete.json','records.jsonl','end_state.pt']:equal_files[EQUAL_METHOD+'/'+task+'/'+n]=sha(loc/n)
    save(OUT/'equal_manifest.json',dict(source=str(EQUAL.relative_to(ROOT)),files=equal_files))
    equal_mixtures=read(EQUAL/'mixtures.json')
    for name in ['requests.json','mapping.json']:(OUT/name).write_bytes((SOURCE/name).read_bytes())
    save(OUT/'choices.json',choices)
    mixtures={};expert_ids=[r['expert_id'] for r in registry]
    development=read(ROOT/'reports/parameter_dpp_development_v1/selections.json');devmatches=0
    for req in requests:
        rid=req['request_id'];r=select(choices[rid],K,expert_ids);mixtures[rid]=r
        for key in ['indices','expert_ids','k','candidates','greedy','refined','logdet','rho','eta']:
            assert r[key]==equal_mixtures[rid][key],(rid,key)
        assert math.isclose(math.fsum(r['weights']),1,abs_tol=1e-12)
        if rid in development:
            assert r['indices']==development[rid]['variants']['dpp_r16_e1'];devmatches+=1
    assert devmatches==240
    save(OUT/'mixtures.json',mixtures)
    parts=read(PARAM/'partitions.json');partition={r:n for t in parts.values() for n,ids_ in t.items() for r in ids_}
    assert set(partition)==ids;save(OUT/'original_partitions.json',partition)
    for task in source['datasets']:
        records=rows(ROOT/source['data_root']/Path(*task.split('.',1))/'test.jsonl')
        assert len(records)==len(mapping[task])==50
        requestmap={r['request_id']:r['request'] for r in requests}
        assert all(row['context']==requestmap[rid] for row,rid in zip(records,mapping[task]))
    deps=dict(equal_protocol['source_sha256'])
    for name in ['parameter_kernel.npy','adapter_registry.json','partitions.json']:
        deps[str((PARAM/name).relative_to(ROOT))]=sha(PARAM/name)
    for rid,h in source['choice_decision_sha256'].items():deps[str((CHOICE/'requests'/rid/'choice.json').relative_to(ROOT))]=h
    deps.update({name:sha(ROOT/name) for name in CODE})
    p=dict(source);p.update(scope='User-authorized full1200 Choice+DPP rho16 eta1 normalized Choice-prob mixture; identical frozen DPP selection; compare with five original methods and DPP equal',
          methods=[METHOD],comparison_methods=ALL,rho=16.,eta=1.,
          routing='Cached full193 Choice positive support; exact Parameter Gram; frozen greedy + strict add/delete/1-swap; no k cap',
          composition='Native sum_i [p_i / sum_selected(p)] B_i A_i; same rank concatenation fusion=False, native scaling1; no factor averaging or cross terms',
          rng=source['rng'],formal_generations=1200,baseline_generations_reused=7200,
          total_generations=1200,selected='dynamic DPP subset identical to prior equal run',
          selected_per_method={METHOD:'dynamic DPP k, identical to prior equal run'},
          weighting='original Choice p_i / math.fsum(selected p); no smoothing, flooring or temperature',
          equal_comparison_source=str(EQUAL.relative_to(ROOT)),
          equal_protocol_sha256=sha(EQUAL/'protocol.json'),
          frozen_equal_selections_reproduced=1200,
          choices_reused=True,baseline_outputs_unchanged=True,api_calls=0,extra_online_base_forwards=0,
          selection_source='Exact routeB Parameter Kernel; rho16eta1 chosen explicitly by user after development study',
          full1200_contains_development=True,original_reserve840_included_by_explicit_user_request=True,
          inference_image=source['inference_image'],analysis_image=source['analysis_image'],physical_gpu=1,
          comparison_source=str(SOURCE.relative_to(ROOT)),source_protocol_sha256=sha(SOURCE/'protocol.json'),
          source_sha256=deps,files={name:sha(OUT/name) for name in ['requests.json','mapping.json','choices.json','mixtures.json','original_partitions.json','baseline_manifest.json','equal_manifest.json']})
    for name in CODE:
        f=OUT/'code_snapshot'/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes((ROOT/name).read_bytes())
    save(OUT/'protocol.json',p)
    ks=[r['k'] for r in mixtures.values()]
    save(OUT/'selection_audit.json',dict(passed=True,requests=1200,rho=16,eta=1,development_matches=240,
         k_mean=statistics.mean(ks),k_min=min(ks),k_max=max(ks),k_histogram=dict(collections.Counter(ks)),
         local_moves=dict(collections.Counter(t['operation'] for r in mixtures.values() for t in r['refined']['trace'])),
         original_choice_unchanged=True,baseline_outputs_frozen=True,identical_equal_subsets=1200,
         selected_choice_mass_mean=statistics.mean(r['selected_choice_mass'] for r in mixtures.values()),
         selected_choice_mass_min=min(r['selected_choice_mass'] for r in mixtures.values()),
         weights_changed_requests=sum(r['weights']!=equal_mixtures[rid]['weights'] for rid,r in mixtures.items()),
         protocol_sha256=sha(OUT/'protocol.json')))
    print('FROZEN1200',json.dumps(read(OUT/'selection_audit.json')),flush=True)


def evaluation(out,runtime):
    from run_logo_baselines_v2 import Evaluation
    from jev_replaced20_scoring import SCORER
    class DppEvaluation(Evaluation):
        def __init__(self):
            super().__init__(out,METHOD,runtime=runtime,scorer=SCORER)
            self.mapping=read(OUT/'mapping.json');self.mixtures=read(OUT/'mixtures.json')
        def retrieve(self,dataset,index):
            r=self.mixtures[self.mapping[dataset][index]]
            return r['indices'],r['weights'],[]
        def predict(self,row,index):
            stop();return super().predict(row,index)
    return DppEvaluation()


def preflight():
    import torch
    from logo193_bf16_runtime import Runtime193
    from test_jev_semantic_gpu import check_packing
    p=verify();runtime=Runtime193();assert runtime.model.generation_config.eos_token_id==128001
    extreme=max(read(OUT/'mixtures.json').values(),key=lambda r:r['k'])
    packing=check_packing(runtime,extreme['indices'],extreme['weights'])
    runtime.activate([]);runtime.check_activation([],[])
    tasks=['adversarial_qa.dbert','dbpedia_14.dbpedia_14','bbh.logical_deduction_three_objects']
    smoke=copy.deepcopy(p);smoke.update(smoke_only=True,datasets=tasks,samples={t:2 for t in tasks})
    full,resumed=OUT/'preflight/uninterrupted',OUT/'preflight/resumed'
    for path in [full,resumed]:save(path/'protocol.json',smoke)
    engine=evaluation(full,runtime)
    for i,t in enumerate(tasks):assert engine.evaluate(t,i)
    engine=evaluation(resumed,runtime)
    if not (resumed/METHOD/tasks[0]/'complete.json').exists():
        assert not engine.evaluate(tasks[0],0,stop_after=1)
        with (resumed/METHOD/tasks[0]/'records.jsonl').open('ab') as f:f.write(b'UNCOMMITTED_INVALID_TAIL\xff\n')
    torch.rand(7,device='cuda');torch.rand(7);np.random.rand(7);random.random();runtime.activate([])
    engine=evaluation(resumed,runtime)
    for i,t in enumerate(tasks):
        assert engine.evaluate(t,i)
        a=rows(full/METHOD/t/'records.jsonl');b=rows(resumed/METHOD/t/'records.jsonl')
        assert [{k:v for k,v in r.items() if k!='seconds'} for r in a]==[{k:v for k,v in r.items() if k!='seconds'} for r in b]
        x=torch.load(full/METHOD/t/'end_state.pt',map_location='cpu',weights_only=True)
        y=torch.load(resumed/METHOD/t/'end_state.pt',map_location='cpu',weights_only=True)
        for name in ['cpu_rng','cuda_rng']:assert torch.equal(x[name],y[name])
        for name in ['active','numpy_rng','python_rng']:assert x[name]==y[name]
    save(OUT/'preflight/passed.json',dict(passed=True,formal_protocol_sha256=sha(OUT/'protocol.json'),
         generations=12,packing=packing,base_isolation=True,continuous_rng_resume_and_cross_task_tokens_equal=True,uncommitted_tail_recovery=True))
    print('PREFLIGHT PASSED',flush=True)


def run():
    from logo193_bf16_runtime import Runtime193
    p=verify();assert read(OUT/'preflight/passed.json')['passed']
    runtime=Runtime193();assert runtime.model.generation_config.eos_token_id==128001
    save(OUT/METHOD/'environment.json',dict(generation_config=runtime.model.generation_config.to_dict(),
         protocol_sha256=sha(OUT/'protocol.json'),physical_gpu=1,rng=p['rng']))
    engine=evaluation(OUT,runtime)
    for position,task in enumerate(p['datasets']):assert engine.evaluate(task,position)
    save(OUT/METHOD/'done.json',dict(complete=True,samples=1200,protocol_sha256=sha(OUT/'protocol.json'),memory=runtime.memory()))
    save(OUT/METHOD/'status.json',dict(status='complete',total_completed=1200,total_expected=1200,updated_unix=time.time()))


def aggregate(array,p,positions=None):
    families=sorted(set(p['families'].values()));means={}
    for fam in families:
        values=[]
        for i,t in enumerate(p['datasets']):
            if p['families'][t]!=fam:continue
            a=np.asarray(array[i]);values.append(float(a.mean()) if positions is None else float(a[positions[t]].mean()))
        means[fam]=statistics.mean(values)
    return dict(macro=statistics.mean(means.values()),same_source=statistics.mean(v for f,v in means.items() if not f.startswith('bbh.')),
                bbh=statistics.mean(v for f,v in means.items() if f.startswith('bbh.')),families=means)


def bootstrap_delta(delta,p,count=2000,positions=None):
    rng=np.random.default_rng(20261103);per=[]
    for i,t in enumerate(p['datasets']):
        a=delta[i] if positions is None else delta[i][positions[t]]
        draws=rng.integers(0,len(a),(count,len(a)));per.append(a[draws].mean(axis=1))
    families=sorted(set(p['families'].values()))
    boot=np.mean([np.mean([per[i] for i,t in enumerate(p['datasets']) if p['families'][t]==fam],axis=0) for fam in families],axis=0)
    point=aggregate(delta,p,positions)['macro']
    flat=np.concatenate([delta[i] if positions is None else delta[i][positions[t]] for i,t in enumerate(p['datasets'])])
    return dict(delta=point,ci95=np.quantile(boot,[.025,.975]).tolist(),wins=int((flat>0).sum()),ties=int((flat==0).sum()),losses=int((flat<0).sum()))


def analyze():
    import torch
    from transformers import AutoTokenizer
    from jev_replaced20_scoring import score
    from logo193_topk_audit import validate_topk_with_ties
    p=verify();assert read(OUT/METHOD/'done.json')['complete']
    tok=AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B',local_files_only=True)
    mapping=read(OUT/'mapping.json');mixtures=read(OUT/'mixtures.json');choices=read(OUT/'choices.json');partition=read(OUT/'original_partitions.json')
    arrays={};units=[];requests=[];audited=0
    old_protocol_hash=sha(SOURCE/'protocol.json');equal_protocol_hash=sha(EQUAL/'protocol.json');new_protocol_hash=sha(OUT/'protocol.json')
    for method in ALL:
        root=OUT if method==METHOD else EQUAL if method==EQUAL_METHOD else SOURCE
        expected_hash=new_protocol_hash if method==METHOD else equal_protocol_hash if method==EQUAL_METHOD else old_protocol_hash
        previous=None;active=list(range(193)) if method.startswith('logo_') else [];arrays[method]=[]
        for task in p['datasets']:
            directory=root/method/task;meta=read(directory/'complete.json');data=rows(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl')
            records=rows(directory/'records.jsonl');assert len(data)==len(records)==50
            assert meta['protocol_sha256']==expected_hash and meta['input_sha256']==p['data_sha256'][task]
            assert meta['records_sha256']==sha(directory/'records.jsonl') and meta['end_state_sha256']==sha(directory/'end_state.pt')
            assert meta['predecessor_end_state_sha256']==previous;previous=meta['end_state_sha256']
            alias=[]
            for i,(r,gold) in enumerate(zip(records,data)):
                rid=mapping[task][i];assert r['index']==i
                assert r['probe_active' if method.startswith('logo_') else 'previous_active']==active
                assert len(r['indices'])==len(set(r['indices']))==len(r['weights'])
                assert all(math.isfinite(w) and w>=0 for w in r['weights'])
                if method=='base':assert r['indices']==r['weights']==[]
                elif method==METHOD:
                    m=mixtures[rid];assert r['indices']==m['indices'] and r['weights']==m['weights']
                    mass=math.fsum(choices[rid][e] for e in m['expert_ids'])
                    assert r['weights']==[choices[rid][e]/mass for e in m['expert_ids']]
                elif method==EQUAL_METHOD:
                    m=read(EQUAL/'mixtures.json')[rid];assert r['indices']==m['indices'] and r['weights']==m['weights']==[1/m['k']]*m['k']
                elif method=='jev_choice_mixture':
                    m=read(SOURCE/'mixtures.json')[rid];assert r['indices']==m['indices'] and r['weights']==m['weights']
                elif method=='loraretriever':assert len(r['indices'])==20 and r['weights']==[.05]*20
                else:
                    cpu=np.argsort(-np.asarray(r['routing_scores']),kind='stable')[:20].tolist()
                    validate_topk_with_ties(r['routing_scores'],r['indices'],r['weights'],cpu)
                text=tok.decode(r['output_tokens'],skip_special_tokens=True).strip();sc=score(text,gold['completion'],task)
                assert r['prediction']==sc['scored_text'] and sc['primary']==r['score']
                ids=np.asarray(tok.encode(gold['context'],truncation=True,max_length=2048),dtype=np.int64)
                assert len(ids)==r['input_tokens'] and hashlib.sha256(ids.tobytes()).hexdigest()==r['input_ids_sha256']
                assert len(r['output_tokens'])==r['generated_tokens']<=256
                active=r['indices'];alias.append(sc['all_alias_sensitivity']);audited+=1
                requests.append(dict(method=method,task=task,family=p['families'][task],request_id=rid,
                     original_partition=partition[rid],em=float(r['score']),all_alias=float(sc['all_alias_sensitivity']),k=len(r['indices'])))
            state=torch.load(directory/'end_state.pt',map_location='cpu',weights_only=True)
            assert state['active']==active and state['method']==method and state['protocol_sha256']==expected_hash
            assert abs(statistics.mean(r['score'] for r in records)-meta['average'])<1e-12
            arrays[method].append([r['score'] for r in records])
            units.append(dict(method=method,task=task,family=p['families'][task],n=50,em=statistics.mean(r['score'] for r in records),
                              all_alias_em=statistics.mean(alias),seconds=sum(r['seconds'] for r in records)))
        arrays[method]=np.asarray(arrays[method],dtype=float)
    assert audited==8400
    totals={m:aggregate(a,p) for m,a in arrays.items()};old=read(SOURCE/'summary.json')
    for m in BASELINES:
        for k in ['macro','same_source','bbh']:assert abs(totals[m][k]-old['totals'][m][k])<1e-12
    for key in ['macro','same_source','bbh']:
        assert abs(totals[EQUAL_METHOD][key]-read(EQUAL/'summary.json')['totals'][EQUAL_METHOD][key])<1e-12
    comparisons={m:bootstrap_delta(arrays[METHOD]-arrays[m],p) for m in COMPARATORS}
    subgroup={}
    for name in ['development','holdout','reserve']:
        positions={t:[i for i,rid in enumerate(mapping[t]) if partition[rid]==name] for t in p['datasets']}
        expected={'development':10,'holdout':5,'reserve':35}[name];assert all(len(v)==expected for v in positions.values())
        subgroup[name]=dict(requests=24*expected,totals={m:aggregate(a,p,positions) for m,a in arrays.items()},
                            comparisons={m:bootstrap_delta(arrays[METHOD]-arrays[m],p,positions=positions) for m in COMPARATORS})
    verify()
    summary=dict(complete=True,audit_passed=True,requests=1200,new_formal_generations=1200,baseline_generations_reused=7200,
          total_generations=1200,selected='dynamic DPP subset identical to prior equal run',
          selected_per_method={METHOD:'dynamic DPP k, identical to prior equal run'},
          weighting='original Choice p_i / math.fsum(selected p); no smoothing, flooring or temperature',
          equal_comparison_source=str(EQUAL.relative_to(ROOT)),
          equal_protocol_sha256=sha(EQUAL/'protocol.json'),
          frozen_equal_selections_reproduced=1200,
                 methods=ALL,totals=totals,dpp_comparisons=comparisons,original_partition_results=subgroup,
                 k=read(OUT/'selection_audit.json'),api_calls=0,extra_online_base_forwards=0,
                 same_generation_protocol_as_baselines=True,rng=p['rng'],single_seed=True,
                 includes_development_requests=True,original_reserve840_now_evaluated=True,
                 protocol_sha256=new_protocol_hash)
    dest=OUT/'comparison';dest.mkdir(exist_ok=True)
    csvsave(dest/'request_scores.csv',requests);csvsave(dest/'unit_scores.csv',units)
    famrows=[dict(family=f,**{m:totals[m]['families'][f] for m in ALL}) for f in sorted(totals[METHOD]['families'])]
    csvsave(dest/'family_scores.csv',famrows)
    save(OUT/'summary.json',summary);write_report(summary);plot(summary)
    save(OUT/'completion_audit.json',dict(passed=True,records_audited=8400,new_formal_generations=1200,
         baseline_records_redecoded_rescored=7200,all_inputs_and_activation_weights=True,
         checkpoint_predecessor_chains=True,unchanged_choice_and_baseline_outputs=True,
         baseline_totals_reproduced=True,protocol_sha256=new_protocol_hash))
    print('COMPLETE',json.dumps(totals),flush=True)


def write_report(s):
    dest=OUT/'comparison';table=['|方法|全部20家族|同源12家族|BBH8|','|---|---:|---:|---:|']
    for m,label in zip(ALL,PRETTY):
        v=s['totals'][m];table.append(f"|{label}|{100*v['macro']:.2f}%|{100*v['same_source']:.2f}%|{100*v['bbh']:.2f}%|")
    (dest/'result_table.md').write_text('\n'.join(table)+'\n')
    lines=['# Choice+DPP rho16 eta1归一化Choice概率Mixture：1200请求七方法对照','',
           '同一1200请求/20家族/24子集/193池，原BF16/2048/256/.6/.9/50/EOS与首行EM、QA首参考。新增方法独立seed0连续流，每10请求checkpoint；无逐请求重置种子，不复用开发集逐请求种子生成。复用原五方法6000条及DPP等权1200条，全部8400重新解码/评分/输入与状态链核验；DPP两种权重逐请求选集完全相同。','']+table
    lines+=['','|DPP相对方法|宏EM差pp|95%配对区间pp|胜/平/负|','|---|---:|---|---|']
    for m,c in s['dpp_comparisons'].items():lines.append(f"|{m}|{100*c['delta']:+.2f}|[{100*c['ci95'][0]:+.2f},{100*c['ci95'][1]:+.2f}]|{c['wins']}/{c['ties']}/{c['losses']}|")
    k=s['k'];lines+=['',f"DPP k均值{k['k_mean']:.4f}，范围{k['k_min']}–{k['k_max']}，分布{k['k_histogram']}。",
       '精确RouteB Parameter Gram；cached Choice正支持集→rho16 eta1 Greedy+严格局部细化→p_i/sum_selected(p)归一化概率native sumBA，rank拼接fusionFalse，无交叉项、无额外Jev或在线Base Probe。',
       '', '## 原数据划分的补充结果','',
       '本次用户明确要求全1200，因此包含240开发与120旧pilot，原840保留也纳入新DPP质量评测。全量成绩不是参数选择后的全新独立测试。原840分组单列，所有请求仍是历史开发过的基准；不与55046完整split跨轮总览混用。']
    for name,sub in s['original_partition_results'].items():
        lines+=['',f"### {name}: {sub['requests']}请求",'', '|方法|20家族宏EM|同源12|BBH8|','|---|---:|---:|---:|']
        for m,label in zip(ALL,PRETTY):
            v=sub['totals'][m];lines.append(f"|{label}|{v['macro']:.2%}|{v['same_source']:.2%}|{v['bbh']:.2%}|")
    lines+=['','单seed、按请求配对且任务内bootstrap2000；各方法仅初始seed相同，生成长度使后续RNG流自然不同，未宣称每请求起始RNG相同。多项区间不当独立显著性或非劣保证。任务选择有历史开发偏差，QA全别名敏感性另存unit_scores.csv。','',
       '指标：子集内均值→家族内子集等权→20家族宏；普通12与BBH8单独等家族平均。原五方法及DPP等权分数逐项复现，原记录与Choice概率均未修改。']
    (dest/'report.md').write_text('\n'.join(lines)+'\n')


def plot(s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=OUT/'comparison'
    cells=[[label]+[f"{100*s['totals'][m][k]:.2f}" for k in ['macro','same_source','bbh']] for m,label in zip(ALL,PRETTY)]
    fig,ax=plt.subplots(figsize=(12.5,4.2));ax.axis('off')
    tab=ax.table(cellText=cells,colLabels=['Method','Macro20 EM%','Source12','BBH8'],cellLoc='center',loc='center',colWidths=[.49,.17,.17,.17])
    tab.auto_set_font_size(False);tab.set_fontsize(10);tab.scale(1,1.8)
    for col in range(4):tab[(7,col)].set_facecolor('#f7dfbf')
    for ext in ['png','pdf']:fig.savefig(dest/('result_table.'+ext),dpi=200,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    ks=s['k']['k_histogram'];x=sorted(int(k) for k in ks);axes[0].bar(x,[ks[str(k)] for k in x],color='#3c789f')
    axes[0].set(title='DPP selected cardinality: rho16 eta1',xlabel='k',ylabel='Requests')
    for i,m in enumerate(COMPARATORS):
        c=s['dpp_comparisons'][m];lo,hi=np.asarray(c['ci95'])*100
        axes[1].plot([lo,hi],[i,i],color='#3c789f');axes[1].scatter(100*c['delta'],i,color='#c97832')
    axes[1].axvline(0,color='black',linestyle='--');axes[1].set_yticks(range(6),PRETTY[:6]);axes[1].invert_yaxis()
    axes[1].set(title='DPP minus baseline: paired95% intervals',xlabel='Macro EM difference (pp)');axes[1].margins(x=.1,y=.15)
    for ext in ['png','pdf']:fig.savefig(dest/('dpp_diagnostics.'+ext),dpi=180)
    plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','preflight','run','analyze']);args=ap.parse_args();globals()[args.stage]()
