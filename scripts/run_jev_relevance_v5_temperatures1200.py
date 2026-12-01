"""New v5 direct relevance cached Score: three fixed temperatures with matched sampling RNG.

All old experiments are read-only. Scoring has its own frozen protocol; this
entrypoint handles GPU adaptation, replay, formal generation and comparison.
"""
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

import compare_legacy_temperature1200 as history
import run_choice_dpp_b095_fit_score_softmax1200 as engine
from choice_dpp_reference_rng import cuda_state_bytes
from jev_dpp_relevance_v5 import decision_weights, RUBRIC_ID, VERSION
import run_jev_request_fit_v4_temperatures1200 as prior
from run_jev_relevance_v5_score1200 import verify as verify_score
from jev_semantic_router import atomic as save, file_sha as sha, digest
from run_choice_dpp_r16_prob1200 import rows, csvsave, aggregate, bootstrap_delta
from choice_dpp_score_softmax import coefficients

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'reports/choice_dpp_relevance_v5_score1200_crn'
TEMPERATURES = (1.0, 1.5, 2.0)
TEMPERATURE = 1.0
OUT = None
METHOD = None
V4_METHODS = ['jev_choice_dpp_request_fit_v4_softmax_t'+tag+'_crn' for tag in ['10','15','20']]
V4_ROOTS = {m:ROOT/('reports/choice_dpp_request_fit_v4_t'+tag+'_1200_crn') for m,tag in zip(V4_METHODS,['10','15','20'])}
COMPARATORS = list(prior.COMPARATORS)+V4_METHODS
ALL = []
LABELS = dict(prior.LABELS)
LABELS.update({m:'DPP v4 Score T='+str(t) for m,t in zip(V4_METHODS,TEMPERATURES)})
EQUAL_METHOD = prior.EQUAL_METHOD
ROLE_METHOD = prior.ROLE_METHOD
FIT_METHOD = prior.FIT_METHOD
T2_METHOD = prior.T2_METHOD
CORE = [EQUAL_METHOD, ROLE_METHOD, history.NEW[0], T2_METHOD, prior.prior.OLD_METHOD, prior.prior.METHOD]+V4_METHODS
CODE = ['scripts/run_jev_relevance_v5_temperatures1200.py',
        'scripts/audit_jev_relevance_v5_temperatures1200.py',
        'scripts/continue_jev_relevance_v5_temperatures1200.py',
        'scripts/compare_jev_relevance_v5_temperatures1200.py',
        'scripts/run_jev_relevance_v5_score1200.py',
        'configs/jev_relevance_v5_temperatures1200.json',
        'tests/test_jev_relevance_v5_experiment.py']


def configure(temperature):
    global TEMPERATURE, OUT, METHOD, ALL
    if isinstance(temperature,bool) or temperature not in TEMPERATURES: raise ValueError('Only authorized T=1,1.5,2')
    TEMPERATURE=float(temperature);tag={1.:'10',1.5:'15',2.:'20'}[TEMPERATURE]
    OUT=ROOT/('reports/choice_dpp_relevance_v5_t'+tag+'_1200_crn')
    METHOD='jev_choice_dpp_relevance_v5_softmax_t'+tag+'_crn'
    ALL=COMPARATORS+[METHOD]
    LABELS[METHOD]='DPP v5 direct relevance Score T='+str(TEMPERATURE)


def read(path): return json.loads(path.read_text())
def history_location(method):
    return V4_ROOTS[method] if method in V4_ROOTS else prior.prior.location(method)
def location(method): return OUT if method==METHOD else history_location(method)
def stop():
    if (OUT/'stop_requested.json').exists() or (SOURCE/'stop_requested.json').exists(): raise RuntimeError('Own stop requested')


def verify(require_routing=False):
    stop();verify_score();p=read(OUT/'protocol.json')
    for name,value in p['source_sha256'].items(): assert sha(ROOT/name)==value,name
    for name,value in p['files'].items(): assert sha(OUT/name)==value,name
    for name,value in read(OUT/'previous_manifest.json')['files'].items(): assert sha(ROOT/name)==value,name
    for task,value in p['data_sha256'].items(): assert sha(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl')==value
    assert p['weight_temperature']==TEMPERATURE and p['score_api_calls']==0
    assert p['score_protocol_sha256']==sha(SOURCE/'score_protocol.json')
    assert read(SOURCE/'host_score_passed.json')['passed'] and read(SOURCE/'score_replay_audit.json')['passed']
    if require_routing: assert read(OUT/'independent_routing_audit.json')['passed']
    return p


def prepare():
    if (OUT/'protocol.json').exists(): verify();return
    q=verify_score();assert read(SOURCE/'host_score_passed.json')['passed']
    assert read(SOURCE/'score_replay_audit.json')['passed']
    OUT.mkdir(parents=True,exist_ok=True)
    reference=read(V4_ROOTS[V4_METHODS[-1]]/'protocol.json');deps=dict(q['source_sha256']);deps.update(reference['source_sha256'])
    frozen=dict(read(V4_ROOTS[V4_METHODS[-1]]/'previous_manifest.json')['files'])
    for method in COMPARATORS:
        oldroot=history_location(method)
        assert read(oldroot/'completion_audit.json')['passed']
        if method not in ['base','loraretriever','logo_norm','logo_entropy','jev_choice_mixture']:
            assert read(oldroot/'independent_completion_audit.json')['passed']
        for name in ['protocol.json','summary.json','completion_audit.json','mixtures.json']:
            frozen[str((oldroot/name).relative_to(ROOT))]=sha(oldroot/name)
        for task in reference['datasets']:
            for name in ['complete.json','records.jsonl','end_state.pt']:
                path=oldroot/method/task/name;frozen[str(path.relative_to(ROOT))]=sha(path)
    for name in ['score_protocol.json','mixtures.json','routing_manifest.json','api_smoke_passed.json',
                 'host_score_passed.json','score_replay_audit.json']:
        frozen[str((SOURCE/name).relative_to(ROOT))]=sha(SOURCE/name)
    for name in ['requests.json','mapping.json','choices.json','cards.json','pool_metadata.json',
                 'selections.json','reference_rng.json','original_partitions.json']:
        (OUT/name).write_bytes((SOURCE/name).read_bytes())
    meta=read(OUT/'pool_metadata.json');cards=read(OUT/'cards.json');previous=read(SOURCE/'mixtures.json')
    mixtures={}
    for rid,m in previous.items():
        path=SOURCE/'decisions'/(rid+'.json');d=read(path)
        ix,w=decision_weights(d,meta,cards);assert ix==m['indices'] and w==m['weights'] and sha(path)==m['decision_sha256']
        value=copy.deepcopy(m);value['source_score_decision_sha256']=value.pop('decision_sha256')
        value['weights']=coefficients(m['expert_ids'],m['scores'],TEMPERATURE)
        value['weight_temperature']=TEMPERATURE;value['nonzero_weight_k']=sum(w>0 for w in value['weights'])
        compatible=copy.deepcopy(d);compatible.update(temperature=TEMPERATURE,
            weights=dict(zip(m['expert_ids'],value['weights'])),nonzero_weight_k=value['nonzero_weight_k'])
        assert decision_weights(compatible,meta,cards)==(ix,value['weights'])
        mixtures[rid]=value
        frozen[str(path.relative_to(ROOT))]=sha(path)
    assert len(mixtures)==1200
    save(OUT/'mixtures.json',mixtures)
    save(OUT/'routing_audit.json',dict(read(SOURCE/'routing_audit.json'),new_api_calls_this_arm=0,
        weight_temperature=TEMPERATURE,mixtures_sha256=sha(OUT/'mixtures.json')))
    save(OUT/'previous_manifest.json',dict(files=frozen))
    for name in CODE:
        deps[name]=sha(ROOT/name);dest=OUT/'code_snapshot'/name
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
    files=['requests.json','mapping.json','choices.json','cards.json','pool_metadata.json','selections.json',
           'reference_rng.json','original_partitions.json','mixtures.json','previous_manifest.json']
    p=dict(reference)
    p.update(version='jev-relevance-v5-temperatures-full1200-v1',algorithm_version=VERSION,rubric_id=RUBRIC_ID,
        scope='New v5 raw-request single-target relevance scores; fixed T='+str(TEMPERATURE),methods=[METHOD],
        comparison_methods=ALL,method_roots={m:str(location(m).relative_to(ROOT)) for m in ALL},
        weight_temperature=TEMPERATURE,formal_generations=1200,baseline_generations_reused=24000,
        primary_comparisons=CORE,score_api_calls=0,new_successful_score_calls_expected=0,
        score_source_calls_reused=16891,score_source=str(SOURCE.relative_to(ROOT)),
        score_protocol_sha256=sha(SOURCE/'score_protocol.json'),
        score_source_protocol_sha256=sha(SOURCE/'score_protocol.json'),
        source_sha256=deps,files={name:sha(OUT/name) for name in files})
    save(OUT/'protocol.json',p);verify();print('FROZEN T',TEMPERATURE,sha(OUT/'protocol.json'),flush=True)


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
    assert audited==25200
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
                    expert_ids=mixes[METHOD][rid]['expert_ids'],scores=mixes[METHOD][rid]['scores'],weights=mixes[METHOD][rid]['weights']))
    newmix=mixes[METHOD]
    features=dict(k_mean=statistics.mean(m['k'] for m in newmix.values()),k_min=min(m['k'] for m in newmix.values()),
        k_max=max(m['k'] for m in newmix.values()),mean_max_weight=statistics.mean(max(m['weights']) for m in newmix.values()),
        mean_effective_k=statistics.mean(1/math.fsum(w*w for w in m['weights']) for m in newmix.values()),
        mean_distance_to_equal=statistics.mean(math.fsum(abs(w-1/m['k']) for w in m['weights']) for m in newmix.values()))
    summary=dict(complete=True,requests=1200,methods=ALL,totals=totals,comparisons=comparisons,
        new_formal_generations=1200,baseline_generations_reused=24000,records_audited=25200,
        original_partition_results=groups,behavior=behavior,weights=features,weight_temperature=TEMPERATURE,
        physical_gpu=read(OUT/METHOD/'environment.json')['physical_gpu'],routing=read(OUT/'routing_audit.json'),
        single_seed=True,historically_used_requests=True,protocol_sha256=sha(OUT/'protocol.json'))
    dest=OUT/'comparison';dest.mkdir(exist_ok=True)
    csvsave(dest/'request_scores.csv',request_rows);csvsave(dest/'unit_scores.csv',unit_rows)
    csvsave(dest/'family_scores.csv',[dict(family=f,**{m:totals[m]['families'][f] for m in ALL}) for f in sorted(totals[METHOD]['families'])])
    csvsave(dest/'paired_requests.csv',paired);save(dest/'discordant_vs_equal.json',discordant)
    save(OUT/'summary.json',summary);report(summary);plot(summary);verify(True)
    save(OUT/'completion_audit.json',dict(passed=True,records_redecoded_rescored=25200,new_generations=1200,
         sampling_starts_verified=1200,old_results_unchanged=True,protocol_sha256=sha(OUT/'protocol.json')))


def report(s):
    dest=OUT/'comparison';table=['|Method|Macro20 EM|Source12|BBH8|','|---|---:|---:|---:|']
    for method in ALL:
        v=s['totals'][method];table.append(f"|{LABELS[method]}|{v['macro']:.2%}|{v['same_source']:.2%}|{v['bbh']:.2%}|")
    (dest/'result_table.md').write_text('\n'.join(table)+'\n')
    lines=['# V5 direct relevance Score: T='+str(TEMPERATURE),'',
        'Frozen Choice/DPP rho16 eta1 beta.95; original native BF16 Mixture and update magnitude.',
        'Same raw NEW v5 relevance Score cache for T1/T1.5/T2. No norm scaling, deletion, blending or confidence weighting.',
        '1200 historically used requests, 24 execution subsets, 20 task families, 193 adapters.',
        'One generation seed with per-request common RNG start. Original first-line EM/first QA reference.',
        'Not an independent holdout or a per-expert utility calibration.','']+table
    lines+=['','|Comparator|Macro delta pp|Paired 95% interval pp|Wins/ties/losses|','|---|---:|---|---|']
    for m,c in s['comparisons'].items():
        lines.append(f"|{LABELS[m]}|{100*c['delta']:+.4f}|[{100*c['ci95'][0]:+.4f},{100*c['ci95'][1]:+.4f}]|{c['wins']}/{c['ties']}/{c['losses']}|")
    lines+=['','All temperature arms were fixed before generation. Bootstrap: within-task paired 2000, seed20261103; multiple comparisons uncorrected.']
    (dest/'report.md').write_text('\n'.join(lines)+'\n')


def plot(s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cells=[[LABELS[m]]+[f"{100*s['totals'][m][key]:.2f}" for key in ['macro','same_source','bbh']] for m in ALL]
    fig,ax=plt.subplots(figsize=(14,8));ax.axis('off')
    tab=ax.table(cellText=cells,colLabels=['Method','Macro20 EM%','Source12','BBH8'],cellLoc='center',loc='center',colWidths=[.55,.15,.15,.15])
    tab.auto_set_font_size(False);tab.set_fontsize(9);tab.scale(1,1.9)
    for j in range(4):tab[(len(ALL),j)].set_facecolor('#f7dfbf')
    for ext in ['png','pdf']:fig.savefig(OUT/'comparison'/('result_table.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)


configure(1.)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','adapt','preflight','run','analyze'])
    parser.add_argument('--temperature',type=float,required=True,choices=TEMPERATURES)
    args=parser.parse_args();configure(args.temperature);globals()[args.stage]()
