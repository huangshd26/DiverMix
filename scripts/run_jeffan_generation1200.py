"""Generate from frozen Jeffan Choice/DPP/weights; compare matched historical1200."""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import time

from kev_local_backend import atomic,digest,file_sha
from run_kev_choice_benchmark import aggregate,paired

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/jeffan_generation1200_v1'
CHOICE=ROOT/'reports/jeffan_choice1200_v1'
OLD=ROOT/'reports/kernel_weight_t075_1200_crn'
METHOD='jeffan_choice_dpp_kernel075'
CONTROLS=['base','loraretriever','logo_norm','logo_entropy','jev','kev','pplx']
LABELS=dict(base='Base',loraretriever='LoRARetriever',logo_norm='LoGo Norm',logo_entropy='LoGo Entropy',
            jev='Official Jev + DPP + Kernel .75',kev='Local Kev-4B + DPP + Kernel .75',
            pplx='Perplexity Flash v1.2 + DPP + Kernel .75',
            jeffan='Jeffan-9B-1211 + DPP + Kernel .75')
CODE=['scripts/run_jeffan_generation1200.py','scripts/continue_jeffan_generation1200.py',
      'scripts/audit_jeffan_generation1200.py','tests/test_jeffan_generation1200.py',
      'scripts/run_kev_choice_benchmark.py','scripts/parameter_dpp.py','scripts/parameter_dpp_refinement.py',
      'scripts/parameter_dpp_quality_floor.py','scripts/choice_kernel_weights.py','scripts/kernel_weight_temperature.py',
      'scripts/choice_dpp_reference_rng.py','scripts/logo193_bf16_runtime.py','scripts/logo_bf16_runtime.py',
      'scripts/run_logo_baselines_v2.py','scripts/jev_replaced20_scoring.py','scripts/logo193_scoring.py',
      'scripts/logo_author_eval_protocol.py','scripts/test_jev_semantic_gpu.py','scripts/kev_local_backend.py']


def read(path):return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as stream:return [json.loads(line) for line in stream if line.strip()]


def stop(out):
    if (out/'stop_requested.json').exists():raise RuntimeError('Own generation experiment stop requested')


def request_key(text):return hashlib.sha256(text.encode()).hexdigest()


def decision_path(out,request):
    # Original request IDs remain unchanged; the index is a frozen experiment input.
    return out/'decisions'/(read(out/'request_index.json')[request_key(request)]+'.json')


def verify(out=OUT,protected=False):
    stop(out);p=read(out/'protocol.json')
    for n,h in p['source_sha256'].items():assert file_sha(ROOT/n)==h,n
    for n,h in p['files'].items():assert file_sha(out/n)==h,n
    for task,h in p['data_sha256'].items():assert file_sha(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl')==h,task
    if protected:
        for n,h in read(out/'previous_manifest.json')['files'].items():assert file_sha(ROOT/n)==h,n
    return p


def prepare():
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():return verify(OUT,True)
    assert read(CHOICE/'controller_status.json')['stage']=='complete'
    assert read(CHOICE/'delivery_manifest.json')['complete']
    assert read(CHOICE/'independent_audit.json')['passed']
    assert read(CHOICE/'independent_audit.json')['original_DPP_sets_replayed_all1200']
    p=read(OLD/'protocol.json');cp=read(CHOICE/'protocol.json')
    assert p['rho']==16 and p['eta']==1 and p['beta']==.95 and p['weight_temperature']==.75
    for n,h in cp['source_sha256'].items():assert file_sha(ROOT/n)==h,n
    reqs=read(CHOICE/'requests.json');mapping=read(CHOICE/'mapping.json')
    assert reqs==read(OLD/'requests.json') and mapping==read(OLD/'mapping.json')
    assert len(reqs)==sum(p['samples'].values())==1200 and len(set(p['families'].values()))==20
    controls=read(ROOT/'reports/kev_choice_dpp1200_v1/controls.json')
    controls['kev']={t:dict(root='reports/kev_choice_dpp1200_v1',method='kev_choice_dpp_kernel075') for t in p['datasets']}
    controls['pplx']={t:dict(root='reports/pplx_generation1200_v1',method='pplx_choice_dpp_kernel075') for t in p['datasets']}
    protected={}
    for name in ['reports/kev_choice_dpp1200_v1/previous_manifest.json','reports/kev_choice_dpp1200_v1/delivery_manifest.json','reports/jeffan_choice1200_v1/delivery_manifest.json','reports/pplx_generation1200_v1/delivery_manifest.json']:
        source=read(ROOT/name)
        if name.endswith('previous_manifest.json'):protected.update(source['files'])
        else:
            directory=(ROOT/name).parent
            for n,h in source['files'].items():protected[str((directory/n).relative_to(ROOT))]=h
        protected[name]=file_sha(ROOT/name)
    for method in CONTROLS:
        for task in p['datasets']:
            c=controls[method][task];folder=ROOT/c['root']/c['method']/task;meta=read(folder/'complete.json')
            assert meta['input_sha256']==p['data_sha256'][task] and meta['samples']==p['samples'][task]
            assert meta['protocol_sha256']==file_sha(ROOT/c['root']/'protocol.json')
            for n,field in [('records.jsonl','records_sha256'),('end_state.pt','end_state_sha256')]:assert file_sha(folder/n)==meta[field]
            for n in ['complete.json','records.jsonl','end_state.pt']:protected[str((folder/n).relative_to(ROOT))]=file_sha(folder/n)
    protected.update(cp['source_sha256'])
    protected.update(cp['protected_sha256'])
    protected.update(read(CHOICE/'delivery_manifest.json')['raw_cache_files'])
    for n,h in protected.items():assert file_sha(ROOT/n)==h,n
    for name,value in [('requests.json',reqs),('mapping.json',mapping),('reference_rng.json',read(OLD/'reference_rng.json')),
                       ('original_partitions.json',read(OLD/'original_partitions.json')),('controls.json',controls),
                       ('previous_manifest.json',dict(files=protected)),('request_index.json',{request_key(r['request']):r['request_id'] for r in reqs})]:atomic(OUT/name,value)
    routed={};counts=[]
    for row in reqs:
        source=CHOICE/'decisions'/(row['request_id']+'.json');name=str(source.relative_to(CHOICE))
        assert file_sha(source)==read(CHOICE/'delivery_manifest.json')['files'][name]
        target=OUT/name;target.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(source,target)
        d=read(target)
        assert d['request_sha256']==digest(row['request']) and d['protocol_sha256']==file_sha(CHOICE/'protocol.json')
        assert d['provider_identity']==cp['provider_identity']
        assert d['mixture']['method_version']=='jeffan-choice-dpp-kernel-t075-diagnostic-v1'
        m=d['mixture'];assert m['rho']==16 and m['eta']==1 and m['beta']==.95 and m['weight_temperature']==.75
        assert len(d['raw_choice']['probabilities'])==193
        routed[name]=file_sha(target);counts.append(m['k'])
    atomic(OUT/'routing_manifest.json',dict(files=routed,source_protocol_sha256=file_sha(CHOICE/'protocol.json')))
    atomic(OUT/'routing_audit.json',dict(passed=True,requests=1200,source_full_replay_passed=True,
        source_audit_sha256=file_sha(CHOICE/'independent_audit.json'),choices_reused=True,new_choice_calls=0,
        dpp_and_weights_unchanged=True,k_mean=statistics.mean(counts),k_min=min(counts),k_max=max(counts)))
    files=['requests.json','mapping.json','reference_rng.json','original_partitions.json','controls.json','previous_manifest.json',
           'request_index.json','routing_manifest.json','routing_audit.json']
    source={n:file_sha(ROOT/n) for n in CODE}
    for n in ['reports/parameter_dpp_v1/parameter_kernel.npy','reports/parameter_dpp_v1/adapter_registry.json',
              'reports/jev_frozen_kernel075_full20_v3/question.json']:
        source[n]=file_sha(ROOT/n)
    protocol=dict(version='jeffan-native-choice-dpp-kernel075-generation1200-v1',methods=[METHOD],
        datasets=p['datasets'],families=p['families'],samples=p['samples'],data_root=p['data_root'],data_sha256=p['data_sha256'],
        generation=p['generation'],inference_image=p['inference_image'],analysis_image=p['analysis_image'],
        formal_generations=1200,experts=193,rho=16.,eta=1.,beta=.95,weight_temperature=.75,fusion=False,
        composition='Original native BF16 weighted LoRA sum, original magnitude; no quantization or cap',
        source_choice_protocol_sha256=file_sha(CHOICE/'protocol.json'),source_choice_complete_sha256=file_sha(CHOICE/'choice_complete.json'),
        source_choice_provider='tattrongvu/Jeffan-9B-1211@27315da182770863ad36371aa6604c78dda2833d',
        choice_provider_identity=cp['provider_identity'],choice_model_profile=cp['model_profile'],
        choices_reused=True,official_api_calls=0,new_choice_calls=0,physical_gpu=0,service_after='Release own GPU0 allocations on exit; leave other jobs and original Jeffan CPU weight cache unchanged',
        controls_reused=CONTROLS,rng='Per-request frozen original official Jev sampling seed0/start offsets; new method and Jev/Kev/Perplexity aligned',
        rng_limitation='Four original Base/Retriever/LoGo controls retain their historical continuous RNG streams; not all-method common-random-number alignment',
        scoring='Original normalized first-line EM, first QA reference; all-alias sensitivity separate',
        aggregation='Equal subsets within family, then equal20 families; same-source12 and BBH8 separately',
        prior_exposure='Historical1200 reused; single seed and previously selected tasks, not independent holdout',
        source_sha256=source,files={n:file_sha(OUT/n) for n in files})
    atomic(OUT/'protocol.json',protocol)
    for n in CODE:
        target=OUT/'code_snapshot'/n;target.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(ROOT/n,target)
    return verify(OUT,True)


def evaluator(out,runtime,experiment=None):
    import torch
    from run_logo_baselines_v2 import Evaluation
    from jev_replaced20_scoring import SCORER
    from choice_dpp_reference_rng import cuda_state_bytes,decode_cuda_state
    experiment=experiment or out;refs=read(experiment/'reference_rng.json');mapping=read(experiment/'mapping.json')
    requests={r['request_id']:r['request'] for r in read(experiment/'requests.json')};manifest=read(experiment/'routing_manifest.json')['files']
    cpu=torch.tensor(refs['cpu_rng_state'],dtype=torch.uint8)
    class JeffanEvaluation(Evaluation):
        def __init__(self):super().__init__(out,METHOD,runtime=runtime,scorer=SCORER)
        def retrieve(self,dataset,index):
            path=decision_path(experiment,requests[mapping[dataset][index]])
            assert file_sha(path)==manifest[str(path.relative_to(experiment))]
            m=read(path)['mixture'];return m['indices'],m['weights'],[]
        def predict(self,row,index):
            stop(experiment)
            if index%10==0 and shutil.disk_usage(experiment).free<2*(1<<30):raise RuntimeError('Disk free below2GiB')
            rid=mapping[row['_dataset']][index];assert row['context']==requests[rid]
            start=refs['requests'][rid]['start_offset']
            torch.set_rng_state(cpu);torch.cuda.set_rng_state(torch.tensor(cuda_state_bytes(0,start),dtype=torch.uint8))
            result=super().predict(row,index);seed,end=decode_cuda_state(torch.cuda.get_rng_state().tolist())
            assert seed==0 and end==start+4*result['generated_tokens'] and torch.equal(torch.get_rng_state(),cpu)
            runtime.check_activation(result['indices'],result['weights'])
            result.update(request_id=rid,rng_seed=0,rng_start_offset=start,rng_end_offset=end,
                choice_provider='jeffan-native',decision_sha256=file_sha(decision_path(experiment,row['context'])))
            return result
    return JeffanEvaluation()


def gpu_chain():
    # Reuse the already tested generation/packing/resume/isolation implementation.
    # All injection is process-local; the frozen historical source file is untouched.
    import run_kev_choice_benchmark as engine
    engine.METHOD=METHOD;engine.verify=verify;engine.stop=stop;engine.evaluator=evaluator;engine.decision_path=decision_path
    engine.gpu_chain(OUT)


def csvwrite(path,items):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)


def analyze():
    import numpy as np
    from transformers import AutoTokenizer
    from jev_replaced20_scoring import score
    p=verify(OUT,True);assert read(OUT/METHOD/'done.json')['complete']
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B',local_files_only=True)
    controls=read(OUT/'controls.json');mapping=read(OUT/'mapping.json');refs=read(OUT/'reference_rng.json')['requests']
    arrays={};details=[];unit=[];behavior={}
    for method in CONTROLS+['jeffan']:
        arrays[method]={};ks=[];seconds=[]
        for task in p['datasets']:
            c=controls[method][task] if method!='jeffan' else dict(root=str(OUT.relative_to(ROOT)),method=METHOD)
            root=ROOT/c['root'];folder=root/c['method']/task;meta=read(folder/'complete.json');records=rows(folder/'records.jsonl')
            assert meta['protocol_sha256']==file_sha(root/'protocol.json') and meta['input_sha256']==p['data_sha256'][task]
            assert file_sha(folder/'records.jsonl')==meta['records_sha256'] and file_sha(folder/'end_state.pt')==meta['end_state_sha256']
            data=rows(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl');assert len(records)==len(data)==p['samples'][task]
            values=[]
            for index,(record,row) in enumerate(zip(records,data)):
                rid=mapping[task][index];assert record['index']==index
                text=tokenizer.decode(record['output_tokens'],skip_special_tokens=True).strip();result=score(text,row['completion'],task)
                assert record['prediction']==result['scored_text'] and record['score']==result['primary']
                ids=np.asarray(tokenizer.encode(row['context'],truncation=True,max_length=2048),dtype=np.int64)
                assert hashlib.sha256(ids.tobytes()).hexdigest()==record['input_ids_sha256'] and len(ids)==record['input_tokens']
                assert 1<=record['generated_tokens']==len(record['output_tokens'])<=256
                if method=='jeffan':
                    path=decision_path(OUT,row['context']);d=read(path)
                    assert record['decision_sha256']==file_sha(path) and record['indices']==d['mixture']['indices'] and record['weights']==d['mixture']['weights']
                if method in ['jeffan','jev','kev','pplx']:
                    assert record['rng_seed']==0 and record['rng_start_offset']==refs[rid]['start_offset']
                    assert record['rng_end_offset']==refs[rid]['start_offset']+4*record['generated_tokens']
                k=len(record['indices']);values.append(float(result['primary']));ks.append(k);seconds.append(record['seconds'])
                details.append(dict(method=method,task=task,family=p['families'][task],request_id=rid,em=float(result['primary']),
                    all_alias=float(result['all_alias_sensitivity']),k=k,generation_seconds=record['seconds'],generated_tokens=record['generated_tokens']))
            assert math.isclose(statistics.mean(values),meta['average'],abs_tol=1e-12)
            arrays[method][task]=values;unit.append(dict(method=method,task=task,family=p['families'][task],n=len(values),em=statistics.mean(values)))
        behavior[method]=dict(k_mean=statistics.mean(ks),k_min=min(ks),k_max=max(ks),generation_seconds=sum(seconds))
    totals={m:aggregate(v,p) for m,v in arrays.items()};comparisons={m:paired(arrays['jeffan'],arrays[m],p) for m in CONTROLS}
    folder=OUT/'comparison';folder.mkdir(exist_ok=True)
    csvwrite(folder/'request_scores.csv',details);csvwrite(folder/'subset_scores.csv',unit)
    families=[dict(family=f,**{m:100*totals[m]['families'][f] for m in totals}) for f in sorted(set(p['families'].values()))]
    csvwrite(folder/'family_scores_percent.csv',families)
    csvwrite(folder/'method_summary_percent.csv',[dict(method=m,macro20_em_percent=100*t['macro'],same_source12_em_percent=100*t['same_source'],bbh8_em_percent=100*t['bbh'],k_mean=behavior[m]['k_mean']) for m,t in totals.items()])
    atomic(OUT/'summary.json',dict(complete=True,requests=1200,families=20,methods=LABELS,totals=totals,comparisons=comparisons,behavior=behavior,
        records_audited=len(details),official_api_calls=0,new_choice_calls=0,historical_controls_reused=True,
        single_seed=True,independent_holdout=False,rng_limitation=p['rng_limitation']))
    lines=['# Jeffan Choice＋原DPP及动态权重：1200条生成对比','',
        '同一批1200请求、20家族/24子集、193专家池；旧Choice/选集/权重完整复用，0新增Choice。','',
        '| 方法 | 宏20 EM % | 同源12 % | BBH8 % | 每请求平均专家数 |','|---|---:|---:|---:|---:|']
    for m,t in totals.items():lines.append(f"| {LABELS[m]} | {100*t['macro']:.4f} | {100*t['same_source']:.4f} | {100*t['bbh']:.4f} | {behavior[m]['k_mean']:.3f} |")
    lines+=['','| Jeffan减对照 | 宏差，百分点 | 配对95%区间，百分点 | 胜／平／负 |','|---|---:|---:|---:|']
    for m,c in comparisons.items():lines.append(f"| {LABELS[m]} | {100*c['delta']:+.4f} | [{100*c['ci95'][0]:+.4f}, {100*c['ci95'][1]:+.4f}] | {c['wins']}／{c['ties']}／{c['losses']} |")
    lines+=['','## 20家族结果，EM百分数','','| 家族 | Base | Retriever | LoGo Norm | LoGo Entropy | Jev | Kev | Perplexity | Jeffan |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in families:lines.append('| '+row['family']+' | '+' | '.join(f'{row[m]:.2f}' for m in totals)+' |')
    lines+=['','公平性：相同请求/数据hash、同一Llama3.1-8B与193专家、原生BF16/fusion=False、相同生成与评分设置。新Jeffan与原Jev/Kev/Perplexity逐请求采样起点一致；四个旧Base/Retriever/LoGo对照保留历史连续随机流，不能称为所有方法完全CRN对齐。',
        '固定rho16/eta1/beta.95、Kernel Tw=.75，不调温度/选集/专家幅度，不截小k。生成输入上限2048/输出256/T.6/p.9/k50/EOS128001沿用原协议。',
        '采用原首行规范化EM，QA使用首参考；all_alias仅敏感性指标。子集在家族内等权，再20家族等权；同源12/BBH8分开报告。',
        '旧7对照完整记录复用并重新解码评分。Jeffan全部选集和动态权重复用原1200 Choice独立审核结果；正式生成前执行原Jev逐token重放、断点续跑和Base隔离门禁。',
        '历史1200多次使用、任务替换选择偏差、单seed限制保留；任务内配对bootstrap2000，未做多重比较校正，不冒称独立确认。',
        '各方法耗时来自不同轮次与GPU负载，不作严格速度比较。完整独立审核见independent_audit.json。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    atomic(OUT/'completion_audit.json',dict(passed=True,records=len(details),all_tokens_decoded_and_rescored=True,
        input_ids_weights_rng_checked=True,protected_artifacts_unchanged=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','gpu-chain','analyze']);args=parser.parse_args()
    {'prepare':prepare,'gpu-chain':gpu_chain,'analyze':analyze}[args.stage]()
