"""Combine the three completed Kernel weight temperatures with all frozen controls."""
import collections
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np

import run_kernel_weight_temperature1200 as run
from jev_semantic_router import atomic as save,file_sha as sha
from run_choice_dpp_r16_prob1200 import rows,csvsave,aggregate,bootstrap_delta

ROOT,SOURCE=run.ROOT,run.SOURCE
OUT=SOURCE/'comparison'


def main():
    from transformers import AutoTokenizer
    from jev_replaced20_scoring import score
    methods=list(run.COMPARATORS);locations={m:run.history_location(m) for m in methods};labels=dict(run.LABELS)
    new=[]
    for t in run.TEMPERATURES:
        run.configure(t);p=run.verify(True);root=run.OUT
        assert run.read(root/'completion_audit.json')['passed'] and run.read(root/'independent_completion_audit.json')['passed']
        assert run.read(root/'summary.json')['weight_temperature']==t
        new.append(run.METHOD);locations[run.METHOD]=root;labels[run.METHOD]=run.LABELS[run.METHOD]
    methods+=new;assert len(methods)==len(set(methods))==29
    mapping=run.read(SOURCE/'mapping.json');parts=run.read(SOURCE/'original_partitions.json')
    refs=run.read(SOURCE/'reference_rng.json');tok=AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B',local_files_only=True)
    records={};arrays={};request_rows=[];units=[];source_pins={}
    for method in methods:
        root=locations[method];q=run.read(root/'protocol.json');arrays[method]=[];records[method]={}
        assert q['data_sha256']==p['data_sha256'] and run.read(root/'mapping.json')==mapping
        for task in p['datasets']:
            path=root/method/task/'records.jsonl';rr=rows(path);gold=rows(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl')
            assert len(rr)==len(gold)==50
            source_pins[str(path.relative_to(ROOT))]=sha(path)
            for i,(r,g) in enumerate(zip(rr,gold)):
                sc=score(tok.decode(r['output_tokens'],skip_special_tokens=True).strip(),g['completion'],task)
                assert r['score']==sc['primary'] and r['prediction']==sc['scored_text'] and r['index']==i
                rid=mapping[task][i]
                request_rows.append(dict(method=method,task=task,family=p['families'][task],index=i,
                    request_id=rid,partition=parts[rid],em=r['score'],prediction=r['prediction'],tokens=r['generated_tokens']))
            records[method][task]=rr;arrays[method].append([r['score'] for r in rr])
            units.append(dict(method=method,task=task,family=p['families'][task],n=50,em=statistics.mean(r['score'] for r in rr)))
        arrays[method]=np.asarray(arrays[method],dtype=float)
    totals={m:aggregate(a,p) for m,a in arrays.items()}
    for m in methods:
        previous=run.read(locations[m]/'summary.json')['totals'][m]
        for key in ['macro','same_source','bbh']:assert abs(previous[key]-totals[m][key])<1e-12
    core=list(run.CORE)
    pairs=[(a,b) for a in new for b in core]+[(new[1],new[0]),(new[2],new[0]),(new[2],new[1])]
    comparisons={a+'_vs_'+b:dict(target=a,reference=b,**bootstrap_delta(arrays[a]-arrays[b],p)) for a,b in pairs}
    paired=[];mixtures={m:run.read(locations[m]/'mixtures.json') for m in new+[run.EQUAL_METHOD]}
    for task in p['datasets']:
        for i,rid in enumerate(mapping[task]):
            row=dict(request_id=rid,task=task,family=p['families'][task],index=i,partition=parts[rid])
            first=mixtures[new[0]][rid]
            for method in new+[run.EQUAL_METHOD]:
                r=records[method][task][i];m=mixtures[method][rid]
                assert m['expert_ids']==first['expert_ids'] and m['indices']==first['indices']
                assert r['indices']==m['indices'] and r['weights']==m['weights']
                assert r['rng_seed']==0 and r['rng_start_offset']==refs['requests'][rid]['start_offset']
                if method in new:assert m['choice_probabilities']==first['choice_probabilities'] and m['conditional_novelty']==first['conditional_novelty']
            for method in new+core:
                r=records[method][task][i]
                row[method+'_em']=r['score'];row[method+'_prediction']=r['prediction'];row[method+'_tokens']=r['generated_tokens']
            paired.append(row)
    assert len(request_rows)==34800 and len(units)==696 and len(paired)==1200
    OUT.mkdir(parents=True,exist_ok=True)
    csvsave(OUT/'request_scores.csv',request_rows);csvsave(OUT/'unit_scores.csv',units);csvsave(OUT/'paired_requests.csv',paired)
    csvsave(OUT/'family_scores.csv',[dict(family=f,**{m:totals[m]['families'][f] for m in methods}) for f in sorted(totals[new[0]]['families'])])
    summary=dict(complete=True,requests=1200,methods=methods,totals=totals,comparisons=comparisons,
        new_methods=new,new_formal_generations=3600,old_generations_reused=31200,records_audited=34800,
        weight_temperatures=list(run.TEMPERATURES),historically_used_requests=True,independent_holdout=False,
        experiment_sha256=sha(SOURCE/'experiment.json'),new_api_calls=0,no_score_weight_inputs=True,
        choice_probabilities_kernel_and_members_identical_across_temperatures=True,T1_is_new_1200_generation_repeat=True,T1_tokens_identical_to_old_kernel=True,
        arm_summaries={m:str((locations[m]/'summary.json').relative_to(ROOT)) for m in new})
    save(OUT/'summary.json',summary)
    lines=['# Kernel-only weight T_w=.75/1/1.5: three new matched1200 runs','',
        'Only Kernel inclusion weight temperature changes; frozen Choice/DPP rho16 eta1 beta.95 and native BF16 Mixture.',
        'Original per-request sampling reference and first-line EM. No deletions, interpolation or norm scaling.',
        'All 1200 requests were historically observed; these comparisons are not independent confirmation.','',
        '|Method|Macro20 EM|Source12|BBH8|','|---|---:|---:|---:|']
    for m in methods:
        v=totals[m];lines.append(f"|{labels[m]}|{v['macro']:.2%}|{v['same_source']:.2%}|{v['bbh']:.2%}|")
    lines+=['','|Comparison|Macro delta pp|Paired 95% interval pp|Wins/ties/losses|','|---|---:|---|---|']
    for c in comparisons.values():
        lines.append(f"|{labels[c['target']]} vs {labels[c['reference']]}|{100*c['delta']:+.4f}|[{100*c['ci95'][0]:+.4f}, {100*c['ci95'][1]:+.4f}]|{c['wins']}/{c['ties']}/{c['losses']}|")
    lines+=['','Intervals: within-task paired bootstrap2000, seed20261103; multiple comparisons uncorrected. No default promotion or expert-utility claim.']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cells=[[labels[m]]+[f'{100*totals[m][k]:.2f}' for k in ['macro','same_source','bbh']] for m in methods]
    fig,ax=plt.subplots(figsize=(14,13.5));ax.axis('off')
    table=ax.table(cellText=cells,colLabels=['Method','Macro20 EM%','Source12','BBH8'],cellLoc='center',loc='center',colWidths=[.58,.14,.14,.14])
    table.auto_set_font_size(False);table.set_fontsize(8);table.scale(1,1.8)
    for i in range(len(methods)-2,len(methods)+1):
        for j in range(4):table[(i,j)].set_facecolor('#dfedff')
    for ext in ['png','pdf']:fig.savefig(OUT/('result_table.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    for name,value in source_pins.items():assert sha(ROOT/name)==value
    save(OUT/'completion_audit.json',dict(passed=True,records_redecoded_rescored=34800,
        paired_request_rows=1200,unit_rows=696,family_rows=20,new_formal_generations=3600,
        source_sha256=source_pins,output_sha256={n:sha(OUT/n) for n in ['summary.json','report.md','request_scores.csv',
            'unit_scores.csv','family_scores.csv','paired_requests.csv','result_table.png','result_table.pdf']}))


if __name__=='__main__':main()
