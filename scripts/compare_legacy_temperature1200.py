"""Frozen two-temperature comparison; only cached old responsibility scores are used."""
import argparse
import collections
import csv
import json
import math
from pathlib import Path
import statistics
import numpy as np
import run_choice_dpp_legacy_temperature1200 as armrun
from run_choice_dpp_r16_prob1200 import read,sha,rows,save,csvsave,aggregate,bootstrap_delta

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/choice_dpp_legacy_temperature_ablation1200'
armrun.configure('t15')
OLD=list(armrun.COMPARATORS)
NEW=[armrun.ARMS[a][2] for a in ['t15','t20']]
ALL=OLD+NEW
CORE=[armrun.B095_METHOD,armrun.LEGACY_T1_METHOD]+NEW
LABELS=dict(zip(OLD,armrun.PRETTY[:-1]))
LABELS.update({NEW[0]:'DPP legacy Score softmax T=1.5',NEW[1]:'DPP legacy Score softmax T=2'})
CODE=['scripts/compare_legacy_temperature1200.py','scripts/audit_legacy_temperature_comparison1200.py']


def location(method):
    for arm in ['t15','t20']:
        _,name,m=armrun.ARMS[arm]
        if method==m:return ROOT/'reports'/name
    return armrun.location(method)


def verify(require_complete=False):
    p=read(OUT/'protocol.json')
    for name,h in p['source_sha256'].items():assert sha(ROOT/name)==h,name
    for name,h in p['files'].items():assert sha(OUT/name)==h,name
    for name,h in read(OUT/'previous_manifest.json')['files'].items():assert sha(ROOT/name)==h,name
    for task,h in p['data_sha256'].items():assert sha(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl')==h,task
    for arm,entry in p['arms'].items():
        r=ROOT/entry['root'];q=read(r/'protocol.json');assert sha(r/'protocol.json')==entry['protocol_sha256']
        assert q['weight_temperature']==entry['temperature'] and q['score_source']==p['score_source']
        if require_complete:
            assert read(r/'controller_status.json')['stage']=='complete'
            assert read(r/'completion_audit.json')['passed'] and read(r/'independent_completion_audit.json')['passed']
            assert read(r/entry['method']/'done.json')['samples']==1200
    return p


def prepare():
    if (OUT/'protocol.json').exists():verify();print('Joint protocol already frozen');return
    OUT.mkdir(exist_ok=True)
    arms={};source={};prior=None
    for arm in ['t15','t20']:
        t=armrun.configure(arm);q=armrun.verify();r=armrun.OUT
        assert read(r/'independent_preflight_audit.json')['passed']
        current=read(r/'previous_manifest.json')
        if prior is not None:assert current==prior
        prior=current;source.update(q['source_sha256'])
        arms[arm]=dict(root=str(r.relative_to(ROOT)),method=armrun.METHOD,temperature=t,
            physical_gpu=q['physical_gpu'],protocol_sha256=sha(r/'protocol.json'))
        source[str((r/'protocol.json').relative_to(ROOT))]=sha(r/'protocol.json')
    for name in ['requests.json','mapping.json','original_partitions.json','reference_rng.json']:
        (OUT/name).write_bytes((armrun.LEGACY_T1/name).read_bytes())
    save(OUT/'previous_manifest.json',prior)
    for name in ['case_analysis/cases.json','case_analysis/audit.json']:
        source[str((armrun.LEGACY_T1/name).relative_to(ROOT))]=sha(armrun.LEGACY_T1/name)
    for name in CODE:
        source[name]=sha(ROOT/name);dest=OUT/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
    p=dict(q);p.update(version='legacy-score-temperature-paired1200-v1',arms=arms,
        scope='Fixed T1.5 and T2 on all1200; no temperature search or method changes',
        comparison_methods=ALL,methods=NEW,method_roots={m:str(location(m).relative_to(ROOT)) for m in ALL},
        method_labels=LABELS,formal_generations=2400,total_generations=2400,baseline_generations_reused=15600,
        selected_per_method={m:'Same cached beta.95 DPP membership and legacy raw scores' for m in NEW},
        independent_total_records=18000,source_sha256=source,
        files={n:sha(OUT/n) for n in ['requests.json','mapping.json','original_partitions.json','reference_rng.json','previous_manifest.json']})
    for key in ['physical_gpu','weight_temperature','temperature_arm','primary_comparison']:
        p.pop(key,None)
    save(OUT/'protocol.json',p);verify();print('JOINT FROZEN',sha(OUT/'protocol.json'),flush=True)


def analyze():
    import torch
    from transformers import AutoTokenizer
    from jev_replaced20_scoring import score
    from logo193_topk_audit import validate_topk_with_ties
    p=verify(True);tok=AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B',local_files_only=True)
    mapping=read(OUT/'mapping.json');parts=read(OUT/'original_partitions.json');refs=read(OUT/'reference_rng.json')
    mixtures={m:read(location(m)/'mixtures.json') for m in ALL if m not in ['base','loraretriever','logo_norm','logo_entropy']}
    arrays={};records_by_method={};request_rows=[];unit_rows=[];audited=0
    for method in ALL:
        root=location(method);ph=sha(root/'protocol.json');previous=None;active=list(range(193)) if method.startswith('logo_') else []
        arrays[method]=[];records_by_method[method]={}
        for task in p['datasets']:
            path=root/method/task;meta=read(path/'complete.json');gold=rows(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl');rr=rows(path/'records.jsonl')
            assert len(rr)==len(gold)==50 and meta['input_sha256']==p['data_sha256'][task]
            assert meta['protocol_sha256']==ph and meta['records_sha256']==sha(path/'records.jsonl') and meta['end_state_sha256']==sha(path/'end_state.pt')
            assert meta['predecessor_end_state_sha256']==previous;previous=meta['end_state_sha256'];values=[];aliases=[]
            for i,(r,g) in enumerate(zip(rr,gold)):
                rid=mapping[task][i];assert r['index']==i and r['probe_active' if method.startswith('logo_') else 'previous_active']==active
                assert len(r['indices'])==len(set(r['indices']))==len(r['weights']) and all(math.isfinite(w) and w>=0 for w in r['weights'])
                if method in mixtures:assert r['indices']==mixtures[method][rid]['indices'] and r['weights']==mixtures[method][rid]['weights']
                elif method=='base':assert r['indices']==r['weights']==[]
                elif method=='loraretriever':assert len(r['indices'])==20 and r['weights']==[.05]*20
                else:validate_topk_with_ties(r['routing_scores'],r['indices'],r['weights'],np.argsort(-np.asarray(r['routing_scores']),kind='stable')[:20].tolist())
                decoded=tok.decode(r['output_tokens'],skip_special_tokens=True).strip();sc=score(decoded,g['completion'],task)
                assert r['prediction']==sc['scored_text'] and r['score']==sc['primary']
                ids=np.asarray(tok.encode(g['context'],truncation=True,max_length=2048),dtype=np.int64)
                assert r['input_ids_sha256']==__import__('hashlib').sha256(ids.tobytes()).hexdigest() and r['input_tokens']==len(ids)
                assert r['generated_tokens']==len(r['output_tokens'])<=256
                if method in CORE:
                    ref=refs['requests'][rid];assert r['rng_seed']==0 and r['rng_start_offset']==ref['start_offset']
                    assert r['rng_end_offset']==ref['start_offset']+4*r['generated_tokens']
                active=r['indices'];values.append(float(sc['primary']));aliases.append(sc['all_alias_sensitivity']);audited+=1
                request_rows.append(dict(method=method,task=task,family=p['families'][task],request_id=rid,original_partition=parts[rid],em=float(sc['primary']),all_alias=float(sc['all_alias_sensitivity']),k=len(r['indices'])))
            state=torch.load(path/'end_state.pt',map_location='cpu',weights_only=True)
            assert state['method']==method and state['protocol_sha256']==ph and state['active']==active
            assert math.isclose(statistics.mean(values),meta['average'],abs_tol=1e-12)
            arrays[method].append(values);records_by_method[method][task]=rr
            unit_rows.append(dict(method=method,task=task,family=p['families'][task],n=50,em=statistics.mean(values),all_alias_em=statistics.mean(aliases),seconds=sum(r['seconds'] for r in rr)))
        arrays[method]=np.asarray(arrays[method]);total=aggregate(arrays[method],p);source=read(root/'summary.json')['totals'][method]
        for key in ['macro','same_source','bbh']:assert abs(total[key]-source[key])<1e-12
    assert audited==18000
    totals={m:aggregate(a,p) for m,a in arrays.items()}
    comparisons={m:{other:bootstrap_delta(arrays[m]-arrays[other],p) for other in ALL if other!=m} for m in NEW}
    groups={}
    for name,n in [('development',10),('holdout',5),('reserve',35)]:
        positions={task:[i for i,rid in enumerate(mapping[task]) if parts[rid]==name] for task in p['datasets']}
        assert all(len(v)==n for v in positions.values())
        groups[name]=dict(requests=24*n,totals={m:aggregate(a,p,positions) for m,a in arrays.items()},
            comparisons={m:{other:bootstrap_delta(arrays[m]-arrays[other],p,positions=positions) for other in CORE if other!=m} for m in NEW})
    cases={c['request_id']:c for c in read(armrun.LEGACY_T1/'case_analysis/cases.json')}
    paired=[];focus=[];behavior={m:{} for m in NEW};length={m:dict(total_tokens=0,reached_cap=0,seconds=0) for m in CORE}
    recovery={m:dict(retained_T1_wins=0,lost_T1_wins=0,repaired_T1_losses=0,persistent_T1_losses=0,new_wins_on_both_wrong=0,new_losses_on_both_correct=0) for m in NEW}
    for task in p['datasets']:
        for i,rid in enumerate(mapping[task]):
            rec={m:records_by_method[m][task][i] for m in CORE};baseline=rec[armrun.LEGACY_T1_METHOD];equal=rec[armrun.B095_METHOD]
            assert all(r['indices']==baseline['indices'] and r['input_ids_sha256']==baseline['input_ids_sha256'] and r['rng_start_offset']==baseline['rng_start_offset'] for r in rec.values())
            row=dict(request_id=rid,task=task,family=p['families'][task],index=i,original_partition=parts[rid],k=len(baseline['indices']))
            for method,label in zip(CORE,['equal','t1','t15','t20']):
                r=rec[method];row.update({label+'_em':r['score'],label+'_prediction':r['prediction'],label+'_tokens':r['generated_tokens']})
                length[method]['total_tokens']+=r['generated_tokens'];length[method]['reached_cap']+=r['generated_tokens']==256;length[method]['seconds']+=r['seconds']
            paired.append(row)
            if rid in cases:focus.append(dict(**row,T1_outcome=cases[rid]['outcome'],category=cases[rid]['category']))
            for method in NEW:
                target=rec[method];v=recovery[method]
                if baseline['score']>equal['score']:v['retained_T1_wins' if target['score'] else 'lost_T1_wins']+=1
                elif baseline['score']<equal['score']:v['repaired_T1_losses' if target['score'] else 'persistent_T1_losses']+=1
                elif baseline['score']==0:v['new_wins_on_both_wrong']+=target['score']==1
                else:v['new_losses_on_both_correct']+=target['score']==0
    assert len(paired)==1200 and len(focus)==20
    for m in NEW:
        for other in [q for q in CORE if q!=m]:
            aa=[records_by_method[m][task][i] for task in p['datasets'] for i in range(50)];bb=[records_by_method[other][task][i] for task in p['datasets'] for i in range(50)]
            behavior[m][other]=dict(token_changes=sum(a['output_tokens']!=b['output_tokens'] for a,b in zip(aa,bb)),first_line_changes=sum(a['prediction']!=b['prediction'] for a,b in zip(aa,bb)))
        v=recovery[m];assert v['retained_T1_wins']+v['lost_T1_wins']==8 and v['repaired_T1_losses']+v['persistent_T1_losses']==12
        c=comparisons[m][armrun.LEGACY_T1_METHOD]
        assert c['wins']==v['repaired_T1_losses']+v['new_wins_on_both_wrong'] and c['losses']==v['lost_T1_wins']+v['new_losses_on_both_correct']
    summary=dict(complete=True,requests=1200,methods=ALL,new_generations=2400,baseline_generations_reused=15600,
        records_audited=18000,totals=totals,comparisons=comparisons,original_partition_results=groups,
        recovery_of_T1_cases=recovery,behavior=behavior,length=length,api_calls=0,
        single_seed=True,historically_used_requests=True,protocol_sha256=sha(OUT/'protocol.json'))
    dest=OUT/'comparison';dest.mkdir(exist_ok=True)
    csvsave(dest/'request_scores.csv',request_rows);csvsave(dest/'unit_scores.csv',unit_rows);csvsave(dest/'paired_requests.csv',paired);csvsave(dest/'focus_cases.csv',focus)
    csvsave(dest/'family_scores.csv',[dict(family=f,**{m:totals[m]['families'][f] for m in ALL}) for f in sorted(totals[NEW[0]]['families'])])
    save(OUT/'summary.json',summary);report(summary)
    verify(True);save(OUT/'completion_audit.json',dict(passed=True,records_redecoded_rescored=18000,new_generations=2400,all_old_sources_unchanged=True,paired_requests=1200,focus_cases=20))
    print('JOINT ANALYSIS COMPLETE',flush=True)


def report(s):
    dest=OUT/'comparison';table=['|方法|宏20 EM|同源12|BBH8|','|---|---:|---:|---:|']
    for m in ALL:
        t=s['totals'][m];table.append(f"|{LABELS[m]}|{t['macro']:.2%}|{t['same_source']:.2%}|{t['bbh']:.2%}|")
    lines=['# 旧职责Score权重温度：T1.5、T2完整1200消融','',
        '只改变原始旧职责Score的softmax温度；T1.5 GPU0、T2 GPU1，各1200，Choice/DPP/成员k/原生Mixture/生成温度.6/原首行EM与逐请求采样起点冻结。0新API。旧13方法15600复用，新2400，共18000重新解码评分。','']+table
    lines+=['','|新温度|相对方法|宏EM差pp|95%配对区间pp|胜/平/负|','|---|---|---:|---|---|']
    for m in NEW:
        for other in CORE:
            if other==m:continue
            c=s['comparisons'][m][other];lines.append(f"|{LABELS[m]}|{LABELS[other]}|{100*c['delta']:+.3f}|[{100*c['ci95'][0]:+.3f},{100*c['ci95'][1]:+.3f}]|{c['wins']}/{c['ties']}/{c['losses']}|")
    lines+=['','## 原T1的8个收益和12个损失','']
    for m,v in s['recovery_of_T1_cases'].items():lines+=[f"{LABELS[m]}：{v}",'']
    lines+=['','全部新请求也已检查，收益保留/损失修复之外，须计入原共同正确的新退步和原共同错误的新收益；具体见paired_requests.csv（1200）和focus_cases.csv（20）。',
        '单seed、同一批历史已用请求（含240开发/120旧pilot/840已用reserve），不是新独立确认。配对bootstrap2000次、seed20261103，比较未多重校正；仅完整执行预定T1.5与2，没有中途调参/停跑。']
    for name,g in s['original_partition_results'].items():
        lines+=['',f"## 原划分{name}（{g['requests']}，历史已使用）",'', '|方法|宏20|同源12|BBH8|','|---|---:|---:|---:|']
        for m in CORE:
            t=g['totals'][m];lines.append(f"|{LABELS[m]}|{t['macro']:.2%}|{t['same_source']:.2%}|{t['bbh']:.2%}|")
    (dest/'report.md').write_text('\n'.join(lines)+'\n');(dest/'result_table.md').write_text('\n'.join(table)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cells=[[LABELS[m]]+[f"{100*s['totals'][m][k]:.2f}" for k in ['macro','same_source','bbh']] for m in ALL]
    fig,ax=plt.subplots(figsize=(14,9));ax.axis('off');tab=ax.table(cellText=cells,colLabels=['Method','Macro20 EM%','Source12','BBH8'],cellLoc='center',loc='center',colWidths=[.55,.15,.15,.15])
    tab.auto_set_font_size(False);tab.set_fontsize(10);tab.scale(1,1.9)
    for i in [len(ALL)-1,len(ALL)]:
        for j in range(4):tab[(i,j)].set_facecolor('#e0edff')
    for ext in ['png','pdf']:fig.savefig(dest/('result_table.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5));xs=[1,1.5,2];ys=[100*s['totals'][m]['macro'] for m in [armrun.LEGACY_T1_METHOD]+NEW]
    ax.plot(xs,ys,'o-',label='Legacy Score softmax');ax.axhline(100*s['totals'][armrun.B095_METHOD]['macro'],color='gray',linestyle='--',label='DPP equal')
    for x,y in zip(xs,ys):ax.annotate(f'{y:.2f}',(x,y),xytext=(0,8),textcoords='offset points',ha='center')
    ax.set_xticks(xs);ax.set_xlabel('Weight temperature T (generation temperature fixed at 0.6)');ax.set_ylabel('Macro20 EM (%)');ax.legend();fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(dest/('temperature_results.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','analyze']);args=ap.parse_args();globals()[args.stage]()
