"""Frozen four-task evaluation with fixed DBpedia2000; original sampling on GPU2."""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/logo193_new4_dbpedia2k_gpu2'
DATA = ROOT / 'data/jev_benchmarks/replaced20_v3'
OLD = ROOT / 'reports/logo193_amazon2k20_bf16'
TASKS = ['ropes.plain_text', 'dbpedia_14.dbpedia_14',
         'bbh.logical_deduction_three_objects', 'bbh.disambiguation_qa']
METHODS = ['base', 'loraretriever', 'logo_norm', 'logo_entropy']


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for b in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    tmp.replace(p)


def rows(p):
    with p.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def check_stop():
    if (OUT / 'stop_requested.json').exists():
        raise RuntimeError('Stop requested for this experiment')


def prepare():
    assert not (OUT / 'protocol.json').exists(), 'Never overwrite a frozen experiment'
    source = read(DATA / 'full20/protocol.json')
    manifest = read(DATA / 'manifest.json')
    assert manifest['version'] == source['version'] == 'jev-replaced20-v3'
    assert read(ROOT / 'reports/jev_replaced20_v3_data_audit/audit.json')['passed']
    files = ['scripts/run_logo193_new4_dbpedia2k_gpu2.py', 'scripts/continue_logo193_new4_dbpedia2k_gpu2.py',
        'scripts/run_logo_baselines_v2.py', 'scripts/run_logo_v2_variants.py',
        'scripts/jev_replaced20_scoring.py', 'scripts/logo193_scoring.py',
        'scripts/logo193_bf16_runtime.py', 'scripts/logo_bf16_runtime.py',
        'scripts/logo193_topk_audit.py', 'scripts/logo_author_eval_protocol.py',
        'scripts/build_logo_retrieval_indices.py', 'vendor/LoGo/utils/model.py',
        'reports/logo193_12family_bbh8/pool.json',
        'reports/logo193_amazon2k20_bf16/indices/centroids.npy',
        'reports/logo193_amazon2k20_bf16/indices/samples.json',
        'models/Llama-3.1-8B/download_manifest.json', 'models/Llama-3.1-8B/config.json',
        'models/Llama-3.1-8B/generation_config.json', 'models/Llama-3.1-8B/tokenizer.json',
        'models/Llama-3.1-8B/tokenizer_config.json',
        'models/LoRARetriever-instructor/download_manifest.json',
        'data/jev_benchmarks/replaced20_v3/manifest.json',
        'data/jev_benchmarks/replaced20_v3/full20/protocol.json']
    hashes = {}
    for task in TASKS:
        src = DATA / 'full20/inputs' / Path(*task.split('.', 1)) / 'test.jsonl'
        assert sha(src) == source['data_sha256'][task]
        assert manifest['files'][str(src.relative_to(DATA))] == sha(src)
        dest = OUT / 'inputs' / Path(*task.split('.', 1)) / 'test.jsonl'
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, dest)
        hashes[task] = sha(dest)
    p = dict(scope='Four replacement tasks: full other3 splits plus fixed DBpedia2000, independent four-method stream',
        dataset_version='jev-replaced20-v3', datasets=TASKS, families={t:t.split('.')[0] if not t.startswith('bbh.') else t for t in TASKS},
        methods=METHODS, samples={t:source['samples'][t] for t in TASKS},
        data_sha256=hashes, data_root=str((OUT/'inputs').relative_to(ROOT)),
        retrieval_index_root=str((OUT/'indices').relative_to(ROOT)),
        source_sha256={name:sha(ROOT/name) for name in files},
        total_per_method=4188, total_generations=16752, execution_units=4, reported_task_families=4,
        experts=193, selected=20, base_selected=0, generation=source['generation'], precision=source['precision'],
        rng='Each method independent seed0 continuous across exactly these4 tasks in this order; original10-row durable checkpoints.',
        routing=source['routing'], scoring=source['scoring'], scoring_module='scripts/jev_replaced20_scoring.py',
        aggregation='Equal4-task macro EM, plus2 ordinary and2 BBH; do not splice into old20-task method stream.',
        gpu_policy='Physical GPU2 only, one worker at a time; GPU0/1 and API jobs untouched.',
        source_protocol_sha256=sha(DATA/'full20/protocol.json'), source_manifest_sha256=sha(DATA/'manifest.json'),
        exact_paper_replication=False, new_results_required=True, reuse_old_generations=False,
        note='Full other3 splits plus fixed DBpedia2000 includes some development inputs; task selection was outcome-conditioned. New scores need not retain demo rankings.',
        inference_image='sha256:29d592e813ac9739788f678c85e8da3344a784f5a661765adef061b672e78ecb',
        analysis_image='sha256:3383d8db9a3c51e397b09fc4f94ff76d6a74967b5c730bb319d94e12a97785f7')
    assert sum(p['samples'].values()) == p['total_per_method']
    for name in files:
        dest=OUT/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,dest)
    save(OUT/'protocol.json',p)
    save(OUT/'controller_status.json',dict(stage='prepared',updated_unix=time.time()))
    print('FROZEN four tasks x four methods:',p['total_generations'],flush=True)


def verify():
    check_stop();p=read(OUT/'protocol.json')
    for name,h in p['source_sha256'].items():assert sha(ROOT/name)==h,name
    for task,h in p['data_sha256'].items():
        assert sha(OUT/'inputs'/Path(*task.split('.',1))/'test.jsonl')==h,task
    return p


def assets():
    p=verify();checked={}
    for item in read(ROOT/'models/Llama-3.1-8B/download_manifest.json')['weight_files']:
        path=ROOT/'models/Llama-3.1-8B'/item['file']
        assert path.stat().st_size==item['bytes'] and sha(path)==item['sha256'],str(path)
        checked[str(path.relative_to(ROOT))]=item['sha256']
    for item in read(ROOT/'models/LoRARetriever-instructor/download_manifest.json')['files']:
        path=ROOT/'models/LoRARetriever-instructor'/item['path']
        assert path.stat().st_size==item['size'] and sha(path)==item['sha256'],str(path)
        checked[str(path.relative_to(ROOT))]=item['sha256']
    save(OUT/'assets_verified.json',dict(passed=True,files=checked,protocol_sha256=sha(OUT/'protocol.json'),
        pool='Runtime193 rehashes all193 adapter weights/configs at every generator load.'))
    print('BASE AND ENCODER ASSETS VERIFIED',len(checked),flush=True)


def encode(smoke=False):
    import numpy as np
    from build_logo_retrieval_indices import INSTRUCTOR,encode as encode_batch,INSTRUCTION
    p=verify();assert read(OUT/'assets_verified.json')['passed']
    dest=OUT/('smoke_indices' if smoke else 'indices');dest.mkdir(exist_ok=True)
    for name in ['centroids.npy','samples.json']:shutil.copyfile(OLD/'indices'/name,dest/name)
    model=INSTRUCTOR(str(ROOT/'models/LoRARetriever-instructor'),device='cuda:0');model.eval()
    for task in TASKS:
        check_stop();inputs=rows(OUT/'inputs'/Path(*task.split('.',1))/'test.jsonl')
        if smoke:inputs=inputs[:2]
        path=dest/(task+'.npy');meta=dest/(task+'.json')
        if meta.exists():
            assert read(meta)['sha256']==sha(path) and read(meta)['input_sha256']==p['data_sha256'][task]
            continue
        partial=dest/(task+'.part.npy');state=dest/(task+'.encoding.json');count=0
        if state.exists():
            st=read(state);assert st['input_sha256']==p['data_sha256'][task] and st['rows']==len(inputs)
            # Recover a crash after the completed data rename but before metadata.
            if not partial.exists() and path.exists():
                assert st['completed']==len(inputs)
                path.replace(partial)
            count=st['completed'];values=np.lib.format.open_memmap(partial,mode='r+')
        else:
            values=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float32,shape=(len(inputs),768))
        for start in range(count,len(inputs),512):
            check_stop();end=min(start+512,len(inputs))
            vectors=encode_batch(model,[r['context'] for r in inputs[start:end]],instructor=True)
            assert vectors.shape==(end-start,768)
            values[start:end]=vectors;values.flush()
            with partial.open('rb') as f:os.fsync(f.fileno())
            save(state,dict(input_sha256=p['data_sha256'][task],rows=len(inputs),completed=end))
            save(dest/'progress.json',dict(task=task,completed=end,total=len(inputs),updated_unix=time.time()))
            print('ENCODE',task,end,'/',len(inputs),flush=True)
        assert np.isfinite(values).all();del values;partial.replace(path)
        save(meta,dict(input_sha256=p['data_sha256'][task],sha256=sha(path),rows=len(inputs),
            shape=[len(inputs),768],instruction=INSTRUCTION,max_seq_length=model.max_seq_length,
            encoder_revision='fa2be6b5d24bc9d434051073f2917f4ba1680c0d'))
        if state.exists():state.unlink()
    save(dest/'status.json',dict(complete=True,queries=sum(2 if smoke else p['samples'][t] for t in TASKS),experts=193))


def evaluation(out,method,runtime):
    import run_logo_baselines_v2 as base
    import run_logo_v2_variants as logo
    from jev_replaced20_scoring import SCORER
    class Eval(base.Evaluation):
        def reset(self):
            super().reset()
            if self.method.startswith('logo_'):self.runtime.activate(list(range(193)))
        def predict(self,row,index):
            check_stop()
            if self.method.startswith('logo_'):return logo.Evaluation.predict(self,row,index)
            return super().predict(row,index)
    return Eval(out,method,runtime=runtime,scorer=SCORER)


def preflight():
    import torch
    import numpy as np
    from logo193_bf16_runtime import Runtime193
    p=verify();assert read(OUT/'smoke_indices/status.json')['complete']
    runtime=Runtime193();assert runtime.model.generation_config.eos_token_id==128001
    for method in METHODS:
        root=OUT/'preflight'/method
        if (root/'passed.json').exists():
            assert read(root/'passed.json')['protocol_sha256']==sha(OUT/'protocol.json');continue
        smoke=copy.deepcopy(p);smoke.update(smoke_only=True,samples={t:2 for t in TASKS},
            retrieval_index_root=str((OUT/'smoke_indices').relative_to(ROOT)))
        full,resumed=root/'uninterrupted',root/'resumed'
        for path in [full,resumed]:save(path/'protocol.json',smoke)
        engine=evaluation(full,method,runtime)
        for pos,task in enumerate(TASKS):assert engine.evaluate(task,pos)
        engine=evaluation(resumed,method,runtime)
        if not (resumed/method/TASKS[0]/'complete.json').exists():
            assert not engine.evaluate(TASKS[0],0,stop_after=1)
            with (resumed/method/TASKS[0]/'records.jsonl').open('ab') as stream:stream.write(b'UNCOMMITTED_INVALID_TAIL\xff\n')
        torch.rand(7,device='cuda');torch.rand(7);np.random.rand(7);random.random();runtime.activate([])
        engine=evaluation(resumed,method,runtime)
        for pos,task in enumerate(TASKS):
            assert engine.evaluate(task,pos)
            a=rows(full/method/task/'records.jsonl');b=rows(resumed/method/task/'records.jsonl')
            assert [{k:v for k,v in r.items() if k!='seconds'} for r in a]==[{k:v for k,v in r.items() if k!='seconds'} for r in b]
            x=torch.load(full/method/task/'end_state.pt',map_location='cpu',weights_only=True)
            y=torch.load(resumed/method/task/'end_state.pt',map_location='cpu',weights_only=True)
            assert torch.equal(x['cpu_rng'],y['cpu_rng']) and torch.equal(x['cuda_rng'],y['cuda_rng'])
            assert x['active']==y['active'] and x['numpy_rng']==y['numpy_rng'] and x['python_rng']==y['python_rng']
        save(root/'passed.json',dict(passed=True,method=method,protocol_sha256=sha(OUT/'protocol.json'),
            replay='all tokens, inputs, experts, scores, weights, CPU/CUDA/Python/NumPy RNG across4 tasks; corrupt tail discarded',
            generations=16,memory=runtime.memory()))
        print('PREFLIGHT PASSED',method,flush=True)
    save(OUT/'preflight/passed.json',dict(passed=True,methods=METHODS,real_gpu_generations=64,protocol_sha256=sha(OUT/'protocol.json')))


def run(method):
    from logo193_bf16_runtime import Runtime193
    p=verify();assert method in METHODS and read(OUT/'preflight/passed.json')['passed']
    if method=='loraretriever':
        assert read(OUT/'indices/status.json')['complete']
        for task in TASKS:
            meta=read(OUT/'indices'/(task+'.json'))
            assert meta['input_sha256']==p['data_sha256'][task] and meta['sha256']==sha(OUT/'indices'/(task+'.npy'))
            assert meta['rows']==p['samples'][task]
    if (OUT/method/'done.json').exists():return
    save(OUT/method/'status.json',dict(status='loading',total_completed=0,total_expected=p['total_per_method']))
    runtime=Runtime193();assert runtime.model.generation_config.eos_token_id==128001
    save(OUT/method/'environment.json',dict(generation_config=runtime.model.generation_config.to_dict(),
        precision=p['precision'],physical_gpu=2,protocol_sha256=sha(OUT/'protocol.json')))
    engine=evaluation(OUT,method,runtime)
    for pos,task in enumerate(TASKS):assert engine.evaluate(task,pos)
    save(OUT/method/'done.json',dict(complete=True,method=method,samples=p['total_per_method'],
        protocol_sha256=sha(OUT/'protocol.json'),memory=runtime.memory(),completed_unix=time.time()))
    save(OUT/method/'status.json',dict(status='complete',total_completed=p['total_per_method'],total_expected=p['total_per_method']))


def analyze():
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from logo193_topk_audit import validate_topk_with_ties
    from jev_replaced20_scoring import score
    p=verify();tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B',local_files_only=True)
    centroids=np.load(OUT/'indices/centroids.npy');stats=[];audited=0;ties=collections_counter()
    for method in METHODS:
        assert read(OUT/method/'done.json')['complete'];previous=None
        active=list(range(193)) if method.startswith('logo_') else []
        for task in TASKS:
            loc=OUT/method/task;meta=read(loc/'complete.json');records=rows(loc/'records.jsonl')
            gold=rows(OUT/'inputs'/Path(*task.split('.',1))/'test.jsonl')
            assert meta['protocol_sha256']==sha(OUT/'protocol.json') and meta['input_sha256']==p['data_sha256'][task]
            assert sha(loc/'records.jsonl')==meta['records_sha256'] and sha(loc/'end_state.pt')==meta['end_state_sha256']
            assert meta['predecessor_end_state_sha256']==previous
            assert len(records)==len(gold)==p['samples'][task];alias=0
            query=np.load(OUT/'indices'/(task+'.npy'),mmap_mode='r') if method=='loraretriever' else None
            for i,(r,g) in enumerate(zip(records,gold)):
                assert r['index']==i and r['probe_active' if method.startswith('logo_') else 'previous_active']==active
                assert len(r['indices'])==len(set(r['indices']))==(0 if method=='base' else 20)
                if method=='loraretriever':
                    values=centroids@query[i];assert np.allclose(values,r['routing_scores'],atol=1e-6)
                    assert torch.topk(torch.from_numpy(values),20).indices.tolist()==r['indices'] and r['weights']==[.05]*20
                elif method.startswith('logo_'):
                    cpu=torch.topk(torch.tensor(r['routing_scores']),20).indices.tolist()
                    diag=validate_topk_with_ties(r['routing_scores'],r['indices'],r['weights'],cpu)
                    ties[method]+=diag['cpu_index_order_differs']
                text=tokenizer.decode(r['output_tokens'],skip_special_tokens=True).strip()
                assert (text.splitlines() or [''])[0]==r['prediction']
                assert len(r['output_tokens'])==r['generated_tokens']<=256
                ids=np.asarray(tokenizer.encode(g['context'],truncation=True,max_length=2048),dtype=np.int64)
                assert len(ids)==r['input_tokens'] and hashlib.sha256(ids.tobytes()).hexdigest()==r['input_ids_sha256']
                scores=score(text,g['completion'],task);assert scores['primary']==r['score']
                alias+=scores['all_alias_sensitivity'];active=r['indices'];audited+=1
                if (i+1)%1000==0:save(OUT/'analysis_progress.json',dict(method=method,task=task,completed=i+1,audited=audited,updated_unix=time.time()))
            correct=sum(r['score'] for r in records);assert abs(correct/len(records)-meta['average'])<1e-12
            stats.append(dict(task=task,method=method,n=len(records),correct=correct,em=100*correct/len(records),
                all_alias_em=100*alias/len(records),seconds=sum(r['seconds'] for r in records)))
            previous=meta['end_state_sha256']
    assert audited==p['total_generations']
    result={t:{m:next(r['em'] for r in stats if r['task']==t and r['method']==m) for m in METHODS} for t in TASKS}
    summary=dict(complete=True,audit_passed=True,audited_generations=audited,results=result,
        macro4={m:sum(result[t][m] for t in TASKS)/4 for m in METHODS},
        all3_strictly_above_base={t:all(result[t][m]>result[t]['base'] for m in METHODS[1:]) for t in TASKS},
        scope='4 replacement tasks only, independent full four-task method streams; not new20 or subset1200',
        ties=dict(ties),single_seed=True)
    dest=OUT/'comparison';dest.mkdir(exist_ok=True)
    with (dest/'task_scores.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(stats[0]));writer.writeheader();writer.writerows(stats)
    table=['|任务|样本数|Base|LoRARetriever|LoGo Norm|LoGo Entropy|','|---|---:|---:|---:|---:|---:|']
    for t in TASKS:table.append('|'+t+'|'+str(p['samples'][t])+'|'+'|'.join(f'{result[t][m]:.2f}' for m in METHODS)+'|')
    table.append('|四任务等权宏EM|—|'+'|'.join(f"{summary['macro4'][m]:.2f}" for m in METHODS)+'|')
    (dest/'result_table.md').write_text('\n'.join(table)+'\n')
    report=['# 新四任务：193池四变体正式结果','',f'四方法各4188条，共{audited}次新生成及完整审计。主指标EM0–100；ROPES首参考，全别名敏感性另列CSV。','']+table+['',
        '独立seed0四任务连续流，BF16生成/FP32 LoGo路由、Top20、temperature.6/top_p.9/top_k50、2048/256。仅GPU2串行；未拼接旧结果或复用demo。',
        '任务按开发demo结果筛选，完整范围包含demo样本；单seed结果不保证显著性。各任务是否仍三个adapter严格高于Base：'+str(summary['all3_strictly_above_base']),
        '这不是新版20任务完整流，也不是1200请求独立流，不能拼旧16任务结果宣称完整新版实验。','']
    (dest/'report.md').write_text('\n'.join(report));save(dest/'summary.json',summary)
    plot(result,summary,p,dest)
    save(OUT/'completion_audit.json',dict(passed=True,generations=audited,methods=METHODS,tasks=TASKS,
        checked='All tokens redecoded/rescored, inputs, records, model assets, Top20/weights, checkpoint predecessor chain',
        protocol_sha256=sha(OUT/'protocol.json'),same_score_ties=dict(ties)))
    save(OUT/'summary.json',summary)
    print('ALL FOUR METHODS AUDITED',audited,flush=True)


def collections_counter():
    from collections import Counter
    return Counter()


def plot(result,summary,p,dest):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['ROPES','DBpedia14','Logical Deduction (3)','Disambiguation QA']
    pretty=['Base','LoRARetriever','LoGo Norm','LoGo Entropy']
    fig,ax=plt.subplots(figsize=(10,4.8));x=np.arange(4);width=.19
    for j,m in enumerate(METHODS):ax.bar(x+(j-1.5)*width,[result[t][m] for t in TASKS],width,label=pretty[j])
    ax.set_xticks(x,labels);ax.set_ylabel('Exact match (%)');ax.set_ylim(0,100);ax.legend(ncol=4)
    ax.set_title('Four replacement tasks | Llama-3.1-8B | 193 adapters | GPU2')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(dest/('task_comparison.'+ext),dpi=200,bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,2.5));ax.axis('off')
    cells=[[labels[i],str(p['samples'][t])]+[f'{result[t][m]:.2f}' for m in METHODS] for i,t in enumerate(TASKS)]
    cells.append(['Macro (4 tasks)','—']+[f"{summary['macro4'][m]:.2f}" for m in METHODS])
    tab=ax.table(cellText=cells,colLabels=['Task','N']+pretty,loc='center',cellLoc='center',colWidths=[.28,.1,.14,.16,.16,.16])
    tab.auto_set_font_size(False);tab.set_fontsize(10);tab.scale(1,1.5)
    for ext in ['png','pdf']:fig.savefig(dest/('result_table.'+ext),dpi=200,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','assets','encode','smoke_encode','preflight','run','analyze'])
    parser.add_argument('--method',choices=METHODS);args=parser.parse_args()
    if args.phase=='run':run(args.method)
    elif args.phase=='encode':encode(False)
    elif args.phase=='smoke_encode':encode(True)
    else:globals()[args.phase]()
