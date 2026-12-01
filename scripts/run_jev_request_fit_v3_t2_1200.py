"""Only T1 -> T2 on cached shared-contract target-only Score v3.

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
from jev_dpp_request_fit_router import decision_weights, RUBRIC_ID, VERSION
from jev_semantic_router import atomic as save, file_sha as sha, digest
from run_choice_dpp_r16_prob1200 import rows, csvsave, aggregate, bootstrap_delta
from choice_dpp_score_softmax import coefficients

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'reports/choice_dpp_request_fit_v3_1200_crn'
OUT = ROOT/'reports/choice_dpp_request_fit_v3_t2_1200_crn'
OLD_METHOD = 'jev_choice_dpp_request_fit_v3_softmax_t1_crn'
TEMPERATURE = 2.0

METHOD = 'jev_choice_dpp_request_fit_v3_softmax_t2_crn'
COMPARATORS = list(history.ALL) + [OLD_METHOD]
ALL = COMPARATORS + [METHOD]
LABELS = dict(history.LABELS, **{OLD_METHOD:'DPP shared-contract target-fit Score T=1', METHOD:'DPP shared-contract target-fit Score T=2'})
EQUAL_METHOD = history.armrun.B095_METHOD
ROLE_METHOD = history.armrun.LEGACY_T1_METHOD
FIT_METHOD = history.armrun.FIT_SOFT_METHOD
T2_METHOD = history.NEW[1]
CORE = [EQUAL_METHOD, ROLE_METHOD, FIT_METHOD, T2_METHOD, OLD_METHOD]
CODE = ['scripts/run_jev_request_fit_v3_t2_1200.py', 'scripts/audit_jev_request_fit_v3_t2_1200.py',
        'scripts/continue_jev_request_fit_v3_t2_1200.py', 'tests/test_jev_request_fit_v3_t2.py',
        'configs/jev_request_fit_v3_t2_1200.json','scripts/run_jev_request_fit_v3_1200.py', 'scripts/audit_jev_request_fit_v3_1200.py',
        'scripts/continue_jev_request_fit_v3_1200.py', 'tests/test_jev_request_fit_v3_experiment.py',
        'scripts/run_choice_dpp_b095_fit_score_softmax1200.py',
        'scripts/compare_legacy_temperature1200.py', 'scripts/run_choice_dpp_legacy_temperature1200.py',
        'scripts/choice_dpp_reference_rng.py', 'scripts/run_choice_dpp_r16_prob1200.py',
        'scripts/run_logo_baselines_v2.py', 'scripts/logo193_bf16_runtime.py',
        'scripts/logo_bf16_runtime.py', 'scripts/test_jev_semantic_gpu.py',
        'scripts/jev_replaced20_scoring.py', 'scripts/logo193_scoring.py',
        'scripts/logo_author_eval_protocol.py', 'scripts/logo193_topk_audit.py']


def read(path): return json.loads(path.read_text())
def location(method): return OUT if method == METHOD else (SOURCE if method == OLD_METHOD else history.location(method))
def stop():
    if (OUT/'stop_requested.json').exists(): raise RuntimeError('Own experiment stop requested')


def verify(require_routing=False):
    stop(); p = read(OUT/'protocol.json')
    for name, value in p['source_sha256'].items(): assert sha(ROOT/name) == value, name
    for name, value in p['files'].items(): assert sha(OUT/name) == value, name
    for name, value in read(OUT/'previous_manifest.json')['files'].items(): assert sha(ROOT/name) == value, name
    for task, value in p['data_sha256'].items():
        assert sha(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl') == value
    assert p['weight_temperature'] == 2. and p['score_api_calls'] == 0
    assert sha(SOURCE/'protocol.json') == p['score_source_protocol_sha256']
    if require_routing:
        assert read(OUT/'independent_routing_audit.json')['passed']
    return p


def prepare():
    if (OUT/'protocol.json').exists(): verify(); print('T2 protocol already frozen'); return
    OUT.mkdir(parents=True,exist_ok=True)
    prior = read(SOURCE/'protocol.json'); delivered = read(SOURCE/'delivery_audit.json')
    assert delivered['passed'] and read(SOURCE/'independent_completion_audit.json')['passed']
    assert read(SOURCE/'independent_routing_audit.json')['passed']
    assert read(SOURCE/'controller_status.json')['stage'] == 'complete'
    config = read(ROOT/'configs/jev_request_fit_v3_t2_1200.json')
    assert config['weight_temperature'] == TEMPERATURE == 2.
    deps = dict(prior['source_sha256'])
    frozen = dict(read(SOURCE/'previous_manifest.json')['files'])
    for name,value in delivered['outputs_sha256'].items():
        assert sha(SOURCE/name) == value,name
        frozen[str((SOURCE/name).relative_to(ROOT))] = value
    frozen[str((SOURCE/'delivery_audit.json').relative_to(ROOT))] = sha(SOURCE/'delivery_audit.json')
    for name,value in frozen.items(): assert sha(ROOT/name) == value,name
    for name in ['requests.json','mapping.json','choices.json','cards.json','pool_metadata.json',
                 'selections.json','reference_rng.json','original_partitions.json']:
        (OUT/name).write_bytes((SOURCE/name).read_bytes())
    previous = read(SOURCE/'mixtures.json'); metadata=read(SOURCE/'pool_metadata.json')
    mapping=read(OUT/'mapping.json'); by_rid={rid:(task,i) for task,rr in mapping.items() for i,rid in enumerate(rr)}
    mixtures={}; features=[]
    for rid,m in previous.items():
        path=SOURCE/'decisions'/(rid+'.json');d=read(path)
        indices,weights=decision_weights(d,metadata)
        assert sha(path)==m['decision_sha256'] and indices==m['indices'] and weights==m['weights']
        value=copy.deepcopy(m);value['source_score_decision_sha256']=value.pop('decision_sha256')
        value['weights']=coefficients(m['expert_ids'],m['scores'],2.)
        value['weight_temperature']=2.;value['nonzero_weight_k']=sum(w>0 for w in value['weights'])
        compatible=copy.deepcopy(d);compatible.update(temperature=2.,weights=dict(zip(m['expert_ids'],value['weights'])),
            nonzero_weight_k=value['nonzero_weight_k'])
        assert decision_weights(compatible,metadata)==(indices,value['weights'])
        mixtures[rid]=value
        old_eff=1/math.fsum(w*w for w in weights);new_eff=1/math.fsum(w*w for w in value['weights'])
        old_dist=math.fsum(abs(w-1/m['k']) for w in weights);new_dist=math.fsum(abs(w-1/m['k']) for w in value['weights'])
        assert new_eff>=old_eff-1e-10 and new_dist<=old_dist+1e-10
        features.append(dict(request_id=rid,task=by_rid[rid][0],index=by_rid[rid][1],k=m['k'],
            t1_effective_k=old_eff,t2_effective_k=new_eff,t1_max_weight=max(weights),t2_max_weight=max(value['weights']),
            t1_distance_to_equal=old_dist,t2_distance_to_equal=new_dist,unchanged_weights=weights==value['weights']))
    assert len(mixtures)==1200
    save(OUT/'mixtures.json',mixtures);csvsave(OUT/'offline_weight_features.csv',features)
    save(OUT/'previous_manifest.json',dict(files=frozen))
    for name in CODE:
        deps[name]=sha(ROOT/name);dest=OUT/'code_snapshot'/name
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
    files=['requests.json','mapping.json','choices.json','cards.json','pool_metadata.json','selections.json',
           'reference_rng.json','original_partitions.json','mixtures.json','offline_weight_features.csv','previous_manifest.json']
    p=dict(prior)
    p.update(version='jev-request-fit-v3-t2-full1200-v1',scope='Only raw Score softmax temperature T1 to T2; same cached v3 Score',
        methods=[METHOD],comparison_methods=ALL,method_roots={m:str(location(m).relative_to(ROOT)) for m in ALL},
        weight_temperature=2.,formal_generations=1200,baseline_generations_reused=19200,
        primary_comparisons=CORE,score_api_calls=0,new_successful_score_calls_expected=0,
        score_source_calls_reused=16891,score_source=str(SOURCE.relative_to(ROOT)),
        score_source_protocol_sha256=sha(SOURCE/'protocol.json'),
        source_sha256=deps,files={name:sha(OUT/name) for name in files})
    save(OUT/'protocol.json',p)
    save(OUT/'weight_mapping_audit.json',dict(passed=True,requests=1200,score_api_calls=0,
        scores_and_members_unchanged=True,weight_temperature=2.,
        t1_mean_effective_k=statistics.mean(f['t1_effective_k'] for f in features),
        t2_mean_effective_k=statistics.mean(f['t2_effective_k'] for f in features),
        t1_mean_max_weight=statistics.mean(f['t1_max_weight'] for f in features),
        t2_mean_max_weight=statistics.mean(f['t2_max_weight'] for f in features),
        t1_mean_distance_to_equal=statistics.mean(f['t1_distance_to_equal'] for f in features),
        t2_mean_distance_to_equal=statistics.mean(f['t2_distance_to_equal'] for f in features),
        identical_coefficients_vs_t1=sum(f['unchanged_weights'] for f in features),protocol_sha256=sha(OUT/'protocol.json')))
    verify();print('T2 FROZEN',sha(OUT/'protocol.json'),flush=True)


def evaluator(out, runtime, mixtures=None):
    # Bind only in-memory module globals to the new output. Its frozen source is
    # unchanged; the existing sampler, checkpoints and activation are reused.
    engine.OUT, engine.METHOD, engine.stop = OUT, METHOD, stop
    instance = engine.evaluation(out, runtime)
    if mixtures is not None: instance.mixtures = mixtures
    return instance


def actual_gpu(): return int(os.environ['JEV_PHYSICAL_GPU'])


def adapt():
    from logo193_bf16_runtime import Runtime193
    from test_jev_semantic_gpu import check_packing
    p = verify(); runtime = Runtime193()
    equal = read(SOURCE/'mixtures.json')
    extreme = max(equal.values(),key=lambda m:m['k'])
    packing = [check_packing(runtime,extreme['indices'],extreme['weights'])]
    runtime.activate([]); runtime.check_activation([],[])
    probe = evaluator(OUT,runtime,equal); probe.reset(); replayed = []
    for task in ['adversarial_qa.dbert','duorc.ParaphraseRC','bbh.causal_judgement','bbh.word_sorting']:
        data = rows(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl')
        old = rows(SOURCE/OLD_METHOD/task/'records.jsonl')
        for i in [0,17]:
            r = probe.predict(dict(data[i],_dataset=task),i)
            for key in ['output_tokens','prediction','score','indices','weights','input_ids_sha256']:
                assert r[key] == old[i][key],(task,i,key)
            replayed.append(dict(task=task,index=i,tokens_identical=True))
    save(OUT/'adaptation_passed.json',dict(passed=True,physical_gpu=actual_gpu(),packing=packing,
         v3_t1_reference_replays=replayed,generations=8,protocol_sha256=sha(OUT/'protocol.json')))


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
    assert audited==20400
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
        new_formal_generations=1200,baseline_generations_reused=19200,records_audited=20400,
        original_partition_results=groups,behavior=behavior,weights=features,weight_temperature=2.,
        physical_gpu=read(OUT/METHOD/'environment.json')['physical_gpu'],routing=read(OUT/'routing_audit.json'),
        single_seed=True,historically_used_requests=True,protocol_sha256=sha(OUT/'protocol.json'))
    dest=OUT/'comparison';dest.mkdir(exist_ok=True)
    csvsave(dest/'request_scores.csv',request_rows);csvsave(dest/'unit_scores.csv',unit_rows)
    csvsave(dest/'family_scores.csv',[dict(family=f,**{m:totals[m]['families'][f] for m in ALL}) for f in sorted(totals[METHOD]['families'])])
    csvsave(dest/'paired_requests.csv',paired);save(dest/'discordant_vs_equal.json',discordant)
    save(OUT/'summary.json',summary);report(summary);plot(summary);verify(True)
    save(OUT/'completion_audit.json',dict(passed=True,records_redecoded_rescored=20400,new_generations=1200,
         sampling_starts_verified=1200,old_results_unchanged=True,protocol_sha256=sha(OUT/'protocol.json')))


def report(s):
    dest=OUT/'comparison';table=['|方法|全部20家族宏EM|同源12|BBH8|','|---|---:|---:|---:|']
    for method in ALL:
        v=s['totals'][method];table.append(f"|{LABELS[method]}|{v['macro']:.2%}|{v['same_source']:.2%}|{v['bbh']:.2%}|")
    (dest/'result_table.md').write_text('\n'.join(table)+'\n')
    lines=['# 共享执行要求＋单专家适配Score v3完整1200实验','',
        '逐值复用新版共享要求单专家Score；只把softmax温度T1改为T2。Choice、DPP rho16/eta1/beta.95成员/k、native Mixture与专家幅度冻结。0新API。',
        '每次评分只看原请求、共享要求、单个公开卡，不看其它候选/排名/概率/金标准。无阈值、删除、插值、confidence或范数处理。',
        '同1200请求、24子集、20家族、193专家。正式新生成1200，旧19200生成冻结复用且重新解码评分。逐请求采样起点与等权、旧职责、旧适配对照一致；其他历史方法保留各自原采样流。',
        f"GPU{s['physical_gpu']}；生成temperature .6/top_p .9/top_k50、输入2048/输出256、EOS128001。首行EM与QA首参考口径不变。",'']+table
    lines+=['','|相对方法|宏EM差pp|95%配对区间pp|胜/平/负|','|---|---:|---|---|']
    for m,c in s['comparisons'].items():
        lines.append(f"|{LABELS[m]}|{100*c['delta']:+.4f}|[{100*c['ci95'][0]:+.4f},{100*c['ci95'][1]:+.4f}]|{c['wins']}/{c['ties']}/{c['losses']}|")
    lines+=['',f"平均k={s['weights']['k_mean']:.6f}，平均有效k={s['weights']['mean_effective_k']:.6f}，平均最大权重={s['weights']['mean_max_weight']:.6f}。",
        '', '原240开发/120旧pilot/840旧reserve均已使用，非新独立保留集。本轮只运行固定T2，不按中途精度改Score/温度；单seed、任务内配对bootstrap2000次，16个比较未多重校正。',
        '离线契约覆盖与输入隔离只证明实现符合设计；真实评分代理和最终组合质量须由结果判断。']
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


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','adapt','preflight','run','analyze'])
    args=parser.parse_args();globals()[args.stage]()
