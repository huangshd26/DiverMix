"""Three no-Score conditional-probability variants, frozen selection and RNG."""
import argparse
import collections
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time
import numpy as np
import run_jev_relevance_v5_temperatures1200 as history
import run_choice_dpp_b095_fit_score_softmax1200 as engine
from choice_dpp_reference_rng import cuda_state_bytes
from choice_kernel_weights import compute,VERSION,VARIANTS
from jev_semantic_router import atomic as save,file_sha as sha
from run_choice_dpp_r16_prob1200 import rows,csvsave,aggregate,bootstrap_delta
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'reports/choice_kernel_weights1200_crn'
BASE=ROOT/'reports/choice_dpp_b095_equal1200_crn'
DESIGN=ROOT/'reports/choice_kernel_weight_design_v1'
PARAM=ROOT/'reports/parameter_dpp_v1'
V5_METHODS=['jev_choice_dpp_relevance_v5_softmax_t'+tag+'_crn' for tag in ['10','15','20']]
V5_ROOTS={m:ROOT/('reports/choice_dpp_relevance_v5_t'+tag+'_1200_crn') for m,tag in zip(V5_METHODS,['10','15','20'])}
COMPARATORS=list(history.COMPARATORS)+V5_METHODS
LABELS=dict(history.LABELS)
LABELS.update({m:'DPP v5 relevance Score T='+str(t) for m,t in zip(V5_METHODS,[1.,1.5,2.])})
EQUAL_METHOD=history.EQUAL_METHOD
CORE=list(history.CORE)+V5_METHODS
VARIANT='quality'
OUT=METHOD=None
ALL=[]
CODE=['scripts/choice_kernel_weights.py','scripts/run_choice_kernel_weights1200.py',
 'scripts/audit_choice_kernel_weights1200.py','scripts/continue_choice_kernel_weights1200.py',
 'scripts/compare_choice_kernel_weights1200.py','scripts/finalize_choice_kernel_weights1200.py',
 'configs/choice_kernel_weights1200.json','tests/test_choice_kernel_weights1200.py']

def configure(variant):
 global VARIANT,OUT,METHOD,ALL
 if variant not in VARIANTS:raise ValueError('Only quality/kernel/joint authorized')
 VARIANT=variant;OUT=ROOT/('reports/choice_kernel_'+variant+'1200_crn')
 METHOD='jev_choice_dpp_b095_'+variant+'_conditional_crn';ALL=COMPARATORS+[METHOD]
 LABELS[METHOD]={'quality':'DPP Choice quality only','kernel':'DPP Parameter Kernel only','joint':'DPP Choice + Kernel joint'}[variant]
def read(p):return json.loads(p.read_text())
def history_location(method):return V5_ROOTS[method] if method in V5_ROOTS else history.history_location(method)
def location(method):return OUT if method==METHOD else history_location(method)
def stop():
 if (OUT/'stop_requested.json').exists() or (SOURCE/'stop_requested.json').exists():raise RuntimeError('Own stop requested')
def verify(require_routing=False):
 stop();p=read(OUT/'protocol.json')
 for name,h in p['source_sha256'].items():assert sha(ROOT/name)==h,name
 for name,h in p['files'].items():assert sha(OUT/name)==h,name
 for name,h in read(OUT/'previous_manifest.json')['files'].items():assert sha(ROOT/name)==h,name
 for task,h in p['data_sha256'].items():assert sha(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl')==h
 assert p['weight_variant']==VARIANT and p['api_calls']==p['score_api_calls']==0
 assert p['algorithm_version']==VERSION and not p['score_inputs']
 if require_routing:assert read(OUT/'independent_routing_audit.json')['passed']
 return p

def prepare():
 if (OUT/'protocol.json').exists():verify();return
 OUT.mkdir(parents=True,exist_ok=True);SOURCE.mkdir(parents=True,exist_ok=True)
 assert read(DESIGN/'audit.json')['passed'] and read(DESIGN/'delivery_audit.json')['passed']
 reference=read(BASE/'protocol.json');deps=dict(reference['source_sha256']);frozen={}
 for name,h in deps.items():assert sha(ROOT/name)==h,name
 for method in COMPARATORS:
  root=history_location(method);assert read(root/'completion_audit.json')['passed']
  for name,h in read(root/'protocol.json')['source_sha256'].items():
   assert sha(ROOT/name)==h,name
   if name in deps:assert deps[name]==h,name
   deps[name]=h
  if method not in ['base','loraretriever','logo_norm','logo_entropy','jev_choice_mixture']:
   assert read(root/'independent_completion_audit.json')['passed']
  for name in ['protocol.json','summary.json','completion_audit.json','mixtures.json','mapping.json']:
   frozen[str((root/name).relative_to(ROOT))]=sha(root/name)
  for task in reference['datasets']:
   for name in ['complete.json','records.jsonl','end_state.pt']:
    path=root/method/task/name;frozen[str(path.relative_to(ROOT))]=sha(path)
 for name in ['requests.json','mapping.json','choices.json','reference_rng.json','original_partitions.json']:
  (OUT/name).write_bytes((BASE/name).read_bytes())
  dest=SOURCE/name
  if dest.exists():assert dest.read_bytes()==(BASE/name).read_bytes()
  else:dest.write_bytes((BASE/name).read_bytes())
 equal=read(BASE/'mixtures.json');choices=read(OUT/'choices.json')
 K=np.load(PARAM/'parameter_kernel.npy',allow_pickle=False);registry=read(PARAM/'adapter_registry.json');ids=[x['expert_id'] for x in registry]
 planned=read(DESIGN/'proposed_weights.json');mixtures={}
 variant_key={'quality':'quality_only_probability','kernel':'kernel_only_probability','joint':'joint_probability'}[VARIANT]
 for rid,m in equal.items():
  value=compute(choices[rid],K,ids,m['indices'],VARIANT)
  assert value['expert_ids']==m['expert_ids'] and value['indices']==planned[rid]['indices']
  assert np.allclose(value['weights'],planned[rid]['variants'][variant_key],atol=1e-14,rtol=1e-12)
  cacheq=np.array([m['quality_squared'][m['candidates'].index(i)] for i in m['indices']])
  assert np.allclose(value['quality_squared'],cacheq,atol=1e-14,rtol=1e-12)
  value['source_equal_mixture_sha256']=sha(BASE/'mixtures.json');mixtures[rid]=value
 assert len(mixtures)==1200
 save(OUT/'mixtures.json',mixtures);save(OUT/'previous_manifest.json',dict(files=frozen))
 save(OUT/'routing_audit.json',dict(passed=True,requests=1200,members=16891,weight_variant=VARIANT,
  no_score_inputs=True,new_api_calls=0,selection_unchanged=True,mixtures_sha256=sha(OUT/'mixtures.json')))
 for name in ['parameter_kernel.npy','adapter_registry.json','kernel_validation.json']:
  deps[str((PARAM/name).relative_to(ROOT))]=sha(PARAM/name)
 for name in ['audit.json','proposed_weights.json','delivery_audit.json']:
  deps[str((DESIGN/name).relative_to(ROOT))]=sha(DESIGN/name)
 for name in CODE:
  deps[name]=sha(ROOT/name);dest=OUT/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
 files=['requests.json','mapping.json','choices.json','reference_rng.json','original_partitions.json','mixtures.json','previous_manifest.json']
 p=dict(reference)
 p.update(version='choice-kernel-three-variants-full1200-v1',algorithm_version=VERSION,
  scope='No new Score: frozen Choice/Parameter DPP selected set, weight variant '+VARIANT,
  methods=[METHOD],comparison_methods=ALL,method_roots={m:str(location(m).relative_to(ROOT)) for m in ALL},
  weight_variant=VARIANT,formal_generations=1200,baseline_generations_reused=27600,
  primary_comparisons=CORE,score_api_calls=0,api_calls=0,score_inputs=False,choices_reused=True,
  weighting='normalize(d/(1+d)); d=q2 / nu / q2*nu for quality/kernel/joint',
  quality_formula='q2=16*(.05+.95*p/global_pmax)',novelty_formula='nu=1/diag(inv(K_selected))',
  composition='native BF16 sum_i w_i DeltaW_i; original magnitude; fusion=False',
  rho=16.,eta=1.,beta=.95,uniform_blending=False,parameter_norm_scaling=False,
  score_source_calls_reused=0,physical_gpu_policy='any idle GPU0/1/2, automatic wait',
  selected_per_method={METHOD:'same exact frozen beta.95 refined DPP members and k'},
  new_successful_score_calls_expected=0,historically_used_requests=True,single_seed=True,
  extra_online_base_forwards=0,source_sha256=deps,files={n:sha(OUT/n) for n in files})
 for name in ['score_source','score_source_protocol_sha256','score_target','rubric_id','score_rubric','score_instructions','score_criteria','weight_temperature','physical_gpu']:
  p.pop(name,None)
 p['routing']='Frozen Choice and beta.95 Parameter DPP selection; conditional-probability weight ablation'
 p['online_fields']=['original request for generation','cached Choice probabilities','Parameter Kernel','fixed selected set']
 save(OUT/'protocol.json',p);verify();print('FROZEN',VARIANT,sha(OUT/'protocol.json'),flush=True)

def evaluator(out, runtime, mixtures=None):
    # Bind only in-memory module globals to the new output. Its frozen source is
    # unchanged; the existing sampler, checkpoints and activation are reused.
    engine.OUT, engine.METHOD, engine.stop = OUT, METHOD, stop
    engine.EQUAL_METHOD = EQUAL_METHOD
    instance = engine.evaluation(out, runtime)
    if mixtures is not None: instance.mixtures = mixtures
    return instance


def actual_gpu(): return int(os.environ['JEV_PHYSICAL_GPU'])


def adapt():
    from logo193_bf16_runtime import Runtime193
    from test_jev_semantic_gpu import check_packing
    p = verify(); runtime = Runtime193()
    equal = read(location(EQUAL_METHOD)/'mixtures.json')
    extreme = max(equal.values(),key=lambda m:m['k'])
    packing = [check_packing(runtime,extreme['indices'],extreme['weights'])]
    runtime.activate([]); runtime.check_activation([],[])
    probe = evaluator(OUT,runtime,equal); probe.reset(); replayed = []
    for task in ['adversarial_qa.dbert','duorc.ParaphraseRC','bbh.causal_judgement','bbh.word_sorting']:
        data = rows(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl')
        old = rows(location(EQUAL_METHOD)/EQUAL_METHOD/task/'records.jsonl')
        for i in [0,17]:
            r = probe.predict(dict(data[i],_dataset=task),i)
            for key in ['output_tokens','prediction','score','indices','weights','input_ids_sha256']:
                assert r[key] == old[i][key],(task,i,key)
            replayed.append(dict(task=task,index=i,tokens_identical=True))
    save(OUT/'adaptation_passed.json',dict(passed=True,physical_gpu=actual_gpu(),packing=packing,
         equal_reference_replays=replayed,generations=8,protocol_sha256=sha(OUT/'protocol.json')))


def preflight():
    import torch
    from logo193_bf16_runtime import Runtime193
    from test_jev_semantic_gpu import check_packing
    p = verify(True); assert read(OUT/'adaptation_passed.json')['passed']
    runtime = Runtime193(); mixtures = read(OUT/'mixtures.json')
    assert runtime.model.generation_config.eos_token_id == 128001
    selected = [max(mixtures.values(),key=lambda m:m['k']),max(mixtures.values(),key=lambda m:max(m['weights']))]
    packing = [check_packing(runtime,m['indices'],m['weights']) for m in selected]
    runtime.activate([]); runtime.check_activation([],[])
    tasks = ['adversarial_qa.dbert','dbpedia_14.dbpedia_14','bbh.logical_deduction_three_objects']
    smoke = dict(p,smoke_only=True,datasets=tasks,samples={t:2 for t in tasks})
    full,resumed = OUT/'preflight/uninterrupted',OUT/'preflight/resumed'
    for path in [full,resumed]: save(path/'protocol.json',smoke)
    model = evaluator(full,runtime)
    for i,task in enumerate(tasks): assert model.evaluate(task,i)
    model = evaluator(resumed,runtime)
    if not (resumed/METHOD/tasks[0]/'complete.json').exists():
        assert not model.evaluate(tasks[0],0,stop_after=1)
        with (resumed/METHOD/tasks[0]/'records.jsonl').open('ab') as f: f.write(b'UNCOMMITTED_INVALID_TAIL\xff\n')
    torch.rand(7,device='cuda');torch.rand(7);np.random.rand(7);random.random();runtime.activate([])
    model = evaluator(resumed,runtime)
    for i,task in enumerate(tasks):
        assert model.evaluate(task,i)
        a,b = rows(full/METHOD/task/'records.jsonl'),rows(resumed/METHOD/task/'records.jsonl')
        assert [{k:v for k,v in r.items() if k!='seconds'} for r in a] == [{k:v for k,v in r.items() if k!='seconds'} for r in b]
        x,y = [torch.load(path/METHOD/task/'end_state.pt',map_location='cpu',weights_only=True) for path in [full,resumed]]
        for key in ['cpu_rng','cuda_rng']: assert torch.equal(x[key],y[key])
        for key in ['active','numpy_rng','python_rng']: assert x[key] == y[key]
    save(OUT/'preflight/passed.json',dict(passed=True,physical_gpu=actual_gpu(),generations=12,packing=packing,
        resume_tokens_all_rng_equal=True,uncommitted_tail_recovered=True,base_isolation=True,
        protocol_sha256=sha(OUT/'protocol.json')))


def run():
    from logo193_bf16_runtime import Runtime193
    p = verify(True); assert read(OUT/'preflight/passed.json')['passed']
    runtime = Runtime193(); assert runtime.model.generation_config.eos_token_id == 128001
    save(OUT/METHOD/'environment.json',dict(generation_config=runtime.model.generation_config.to_dict(),
        protocol_sha256=sha(OUT/'protocol.json'),physical_gpu=actual_gpu(),rng=p['rng']))
    model = evaluator(OUT,runtime)
    for i,task in enumerate(p['datasets']): assert model.evaluate(task,i)
    save(OUT/METHOD/'done.json',dict(complete=True,samples=1200,protocol_sha256=sha(OUT/'protocol.json'),memory=runtime.memory()))
    save(OUT/METHOD/'status.json',dict(status='complete',total_completed=1200,total_expected=1200,updated_unix=time.time()))


def analyze():
    import torch
    from transformers import AutoTokenizer
    from jev_replaced20_scoring import score
    from logo193_topk_audit import validate_topk_with_ties
    p = verify(True); assert read(OUT/METHOD/'done.json')['complete']
    tok = AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B',local_files_only=True)
    mapping,parts,refs = [read(OUT/name) for name in ['mapping.json','original_partitions.json','reference_rng.json']]
    mixes = {m:read(location(m)/'mixtures.json') for m in ALL if m not in ['base','loraretriever','logo_norm','logo_entropy']}
    arrays,records_by_method,request_rows,unit_rows = {},{},{},[]
    request_rows = []; audited = 0
    for method in ALL:
        root = location(method); ph = sha(root/'protocol.json'); previous = None
        active = list(range(193)) if method.startswith('logo_') else []
        arrays[method] = [];records_by_method[method] = {}
        for task in p['datasets']:
            path = root/method/task; meta = read(path/'complete.json')
            data = rows(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl'); rr = rows(path/'records.jsonl')
            assert len(rr) == len(data) == 50 and meta['protocol_sha256'] == ph
            assert meta['input_sha256'] == p['data_sha256'][task]
            assert sha(path/'records.jsonl') == meta['records_sha256'] and sha(path/'end_state.pt') == meta['end_state_sha256']
            assert meta['predecessor_end_state_sha256'] == previous;previous=meta['end_state_sha256']
            values = []
            for i,(r,g) in enumerate(zip(rr,data)):
                rid=mapping[task][i];assert r['index']==i
                assert r['probe_active' if method.startswith('logo_') else 'previous_active']==active
                assert len(r['indices'])==len(set(r['indices']))==len(r['weights'])
                assert all(math.isfinite(w) and w>=0 for w in r['weights'])
                if method in mixes: assert r['indices']==mixes[method][rid]['indices'] and r['weights']==mixes[method][rid]['weights']
                elif method=='base': assert r['indices']==r['weights']==[]
                elif method=='loraretriever': assert len(r['indices'])==20 and r['weights']==[.05]*20
                else: validate_topk_with_ties(r['routing_scores'],r['indices'],r['weights'],np.argsort(-np.asarray(r['routing_scores']),kind='stable')[:20].tolist())
                decoded=tok.decode(r['output_tokens'],skip_special_tokens=True).strip(); sc=score(decoded,g['completion'],task)
                assert r['prediction']==sc['scored_text'] and r['score']==sc['primary']
                ids=np.asarray(tok.encode(g['context'],truncation=True,max_length=2048),dtype=np.int64)
                assert len(ids)==r['input_tokens'] and hashlib.sha256(ids.tobytes()).hexdigest()==r['input_ids_sha256']
                assert r['generated_tokens']==len(r['output_tokens'])<=256
                if method==METHOD or method in CORE:
                    ref=refs['requests'][rid];assert r['rng_seed']==0 and r['rng_start_offset']==ref['start_offset']
                    assert r['rng_end_offset']==ref['start_offset']+4*r['generated_tokens']
                active=r['indices'];values.append(float(sc['primary']));audited+=1
                request_rows.append(dict(method=method,task=task,family=p['families'][task],request_id=rid,
                    original_partition=parts[rid],em=float(sc['primary']),all_alias=float(sc['all_alias_sensitivity']),k=len(r['indices'])))
            state=torch.load(path/'end_state.pt',map_location='cpu',weights_only=True)
            assert state['active']==active and state['method']==method and state['protocol_sha256']==ph
            if method==METHOD:
                assert state['cuda_rng'].tolist()==cuda_state_bytes(0,rr[-1]['rng_end_offset'])
                assert state['cpu_rng'].tolist()==refs['cpu_rng_state']
            assert math.isclose(statistics.mean(values),meta['average'],abs_tol=1e-12)
            records_by_method[method][task]=rr;arrays[method].append(values)
            unit_rows.append(dict(method=method,task=task,family=p['families'][task],n=50,em=statistics.mean(values),seconds=sum(r['seconds'] for r in rr)))
        arrays[method]=np.asarray(arrays[method],dtype=float)
    assert audited==28800
    totals={m:aggregate(a,p) for m,a in arrays.items()}
    for m in COMPARATORS:
        old=read(location(m)/'summary.json')['totals'][m]
        for key in ['macro','same_source','bbh']:assert abs(totals[m][key]-old[key])<1e-12
    comparisons={m:bootstrap_delta(arrays[METHOD]-arrays[m],p) for m in COMPARATORS}
    groups={}
    for name,n in [('development',10),('holdout',5),('reserve',35)]:
        pos={task:[i for i,rid in enumerate(mapping[task]) if parts[rid]==name] for task in p['datasets']}
        assert all(len(v)==n for v in pos.values())
        groups[name]=dict(requests=24*n,totals={m:aggregate(a,p,pos) for m,a in arrays.items()},
            comparisons={m:bootstrap_delta(arrays[METHOD]-arrays[m],p,positions=pos) for m in CORE})
    paired,discordant=[],[];behavior={m:dict(token_changes=0,first_line_changes=0) for m in CORE}
    raw_requests={r['request_id']:r['request'] for r in read(OUT/'requests.json')}
    for task in p['datasets']:
        for i,rid in enumerate(mapping[task]):
            target=records_by_method[METHOD][task][i]
            row=dict(request_id=rid,task=task,family=p['families'][task],index=i,original_partition=parts[rid],k=len(target['indices']))
            for method in [METHOD]+CORE:
                r=records_by_method[method][task][i]
                assert r['indices']==target['indices'] and r['input_ids_sha256']==target['input_ids_sha256']
                row.update({method+'_em':r['score'],method+'_prediction':r['prediction'],method+'_tokens':r['generated_tokens']})
                if method!=METHOD:
                    behavior[method]['token_changes']+=r['output_tokens']!=target['output_tokens']
                    behavior[method]['first_line_changes']+=r['prediction']!=target['prediction']
            paired.append(row)
            equal=records_by_method[EQUAL_METHOD][task][i]
            if equal['score']!=target['score']:
                discordant.append(dict(**row,request=raw_requests[rid],outcome='gain' if target['score'] else 'loss',
                    expert_ids=mixes[METHOD][rid]['expert_ids'],weight_explanations={key:mixes[METHOD][rid][key] for key in ['choice_probabilities','quality_squared','conditional_novelty','used_conditional_odds','conditional_inclusion']},weights=mixes[METHOD][rid]['weights']))
    newmix=mixes[METHOD]
    features=dict(k_mean=statistics.mean(m['k'] for m in newmix.values()),k_min=min(m['k'] for m in newmix.values()),
        k_max=max(m['k'] for m in newmix.values()),mean_max_weight=statistics.mean(max(m['weights']) for m in newmix.values()),
        mean_effective_k=statistics.mean(1/math.fsum(w*w for w in m['weights']) for m in newmix.values()),
        mean_distance_to_equal=statistics.mean(math.fsum(abs(w-1/m['k']) for w in m['weights']) for m in newmix.values()))
    summary=dict(complete=True,requests=1200,methods=ALL,totals=totals,comparisons=comparisons,
        new_formal_generations=1200,baseline_generations_reused=27600,records_audited=28800,
        original_partition_results=groups,behavior=behavior,weights=features,weight_variant=VARIANT,
        physical_gpu=read(OUT/METHOD/'environment.json')['physical_gpu'],routing=read(OUT/'routing_audit.json'),
        single_seed=True,historically_used_requests=True,protocol_sha256=sha(OUT/'protocol.json'))
    dest=OUT/'comparison';dest.mkdir(exist_ok=True)
    csvsave(dest/'request_scores.csv',request_rows);csvsave(dest/'unit_scores.csv',unit_rows)
    csvsave(dest/'family_scores.csv',[dict(family=f,**{m:totals[m]['families'][f] for m in ALL}) for f in sorted(totals[METHOD]['families'])])
    csvsave(dest/'paired_requests.csv',paired);save(dest/'discordant_vs_equal.json',discordant)
    save(OUT/'summary.json',summary);report(summary);plot(summary);verify(True)
    save(OUT/'completion_audit.json',dict(passed=True,records_redecoded_rescored=28800,new_generations=1200,
         sampling_starts_verified=1200,old_results_unchanged=True,protocol_sha256=sha(OUT/'protocol.json')))


def report(s):
    dest=OUT/'comparison';table=['|Method|Macro20 EM|Source12|BBH8|','|---|---:|---:|---:|']
    for method in ALL:
        v=s['totals'][method];table.append(f"|{LABELS[method]}|{v['macro']:.2%}|{v['same_source']:.2%}|{v['bbh']:.2%}|")
    (dest/'result_table.md').write_text('\n'.join(table)+'\n')
    lines=['# No-Score Choice/Kernel weight variant: '+VARIANT,'',
        'Frozen Choice/DPP rho16 eta1 beta.95; original native BF16 Mixture and update magnitude.',
        'Only cached Choice and Parameter Kernel inputs. No Score calls, norm scaling, deletion or blending.',
        '1200 historically used requests, 24 execution subsets, 20 task families, 193 adapters.',
        'One generation seed with per-request common RNG start. Original first-line EM/first QA reference.',
        'Not an independent holdout or a per-expert utility calibration.','']+table
    lines+=['','|Comparator|Macro delta pp|Paired 95% interval pp|Wins/ties/losses|','|---|---:|---|---|']
    for m,c in s['comparisons'].items():
        lines.append(f"|{LABELS[m]}|{100*c['delta']:+.4f}|[{100*c['ci95'][0]:+.4f},{100*c['ci95'][1]:+.4f}]|{c['wins']}/{c['ties']}/{c['losses']}|")
    lines+=['','All three variants were fixed before generation. Bootstrap: within-task paired 2000, seed20261103; multiple comparisons uncorrected.']
    (dest/'report.md').write_text('\n'.join(lines)+'\n')


def plot(s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cells=[[LABELS[m]]+[f"{100*s['totals'][m][key]:.2f}" for key in ['macro','same_source','bbh']] for m in ALL]
    fig,ax=plt.subplots(figsize=(14,11));ax.axis('off')
    tab=ax.table(cellText=cells,colLabels=['Method','Macro20 EM%','Source12','BBH8'],cellLoc='center',loc='center',colWidths=[.55,.15,.15,.15])
    tab.auto_set_font_size(False);tab.set_fontsize(9);tab.scale(1,1.9)
    for j in range(4):tab[(len(ALL),j)].set_facecolor('#f7dfbf')
    for ext in ['png','pdf']:fig.savefig(OUT/'comparison'/('result_table.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)


configure('quality')
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','adapt','preflight','run','analyze'])
 parser.add_argument('--variant',required=True,choices=VARIANTS)
 args=parser.parse_args();configure(args.variant);globals()[args.stage]()
