"""Re-decode and compare five complete, paired CodeXGLUE streams."""
import csv
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from codexglue_table2 import METHODS, ROOT, OUT, TASKS, atomic, jsonl, read, sha, source
from logo_author_eval_protocol import first_line, load_author_scorer


def write_table(path, rows):
    temp=path.with_suffix('.tmp')
    with temp.open('w', newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def summarize():
    protocol=read(OUT/'protocol.json')
    identity=sha(OUT/'protocol.json')
    tok=AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B',local_files_only=True)
    scorer=load_author_scorer(ROOT)
    metrics={name:[] for name in ('bleu','full_output_bleu','multiline_percent')}
    differences=[]
    method_deltas=[]
    for method in METHODS:
        assert read(OUT/method/'done.json')==dict(samples=33708,protocol_sha256=identity)
    for task in TASKS:
        assert sha(source(task))==protocol['data_sha256'][task]
        data=jsonl(source(task))
        per_method=[]
        tables={name:dict(task=task,n=len(data)) for name in metrics}
        shared=None
        for method in METHODS:
            folder=OUT/method/task
            finish=read(folder/'complete.json')
            assert finish['protocol_sha256']==identity and finish['records_sha256']==sha(folder/'records.jsonl')
            assert finish['end_state_sha256']==sha(folder/'end_state.pt')
            records=jsonl(folder/'records.jsonl')
            assert len(records)==len(data)
            inputs=[r['input_ids_sha256'] for r in records]
            if shared is None:
                shared=inputs
            assert shared==inputs
            scores=[]; full=[]; multiline=[]
            for i,(r,row) in enumerate(zip(records,data)):
                assert r['index']==i
                text=tok.decode(r['output_tokens'],skip_special_tokens=True).strip()
                first=first_line(text)
                assert first==r['prediction']
                score=scorer(first,row['completion'],task)
                assert abs(score-r['score'])<1e-12
                scores.append(100*score)
                full.append(100*scorer(text,row['completion'],task))
                multiline.append(100*(len(text.splitlines())>1))
            for name,values in zip(metrics,(scores,full,multiline)):
                tables[name][method]=float(np.mean(values))
            per_method.append(scores)
        for name in metrics:
            metrics[name].append(tables[name])
        values=np.array(per_method)
        method_deltas.append((values[-1]-values[:-1]).T)
        differences.append(dict(task=task,**dict(zip(METHODS[:-1],method_deltas[-1].mean(axis=0)))))
    for name,rows in metrics.items():
        rows.append(dict(task='macro',n=33708,**{m:float(np.mean([r[m] for r in rows])) for m in METHODS}))
        write_table(OUT/(name+'.csv'),rows)
    delta=np.mean([d.mean(axis=0) for d in method_deltas],axis=0)
    rng=np.random.default_rng(0)
    draws=np.zeros((10000,4))
    for start in range(0,len(draws),32):
        batch=draws[start:start+32]
        for pos,values in enumerate(method_deltas):
            if pos!=2:
                indices=rng.integers(len(values),size=(len(batch),len(values)))
            # Positions 1 and 2 are the two directions of the same 1,000 pairs.
            batch+=values[indices].mean(axis=1)/5
    primary=[0,2,3]
    p=(1+(np.abs(draws-delta)>=np.abs(delta)).sum(axis=0))/(1+len(draws))
    order=sorted(primary,key=lambda i:p[i])
    adjusted={}
    last=0
    for rank,i in enumerate(order):
        last=max(last,min(1.,(len(order)-rank)*p[i]))
        adjusted[i]=last
    comparison=[]
    for i,method in enumerate(METHODS[:-1]):
        lo,hi=np.quantile(draws[:,i],[.025,.975])
        comparison.append(dict(comparator=method,macro_delta=delta[i],ci_low=lo,ci_high=hi,
                               primary=i in primary,p_holm=adjusted.get(i,'')))
    write_table(OUT/'macro_comparison.csv',comparison)
    write_table(OUT/'task_differences.csv',differences)
    atomic(OUT/'completion_audit.json',dict(passed=True,records=168540,protocol_sha256=identity,
           scorer='LoGo sentence BLEU-4 method1',bootstrap_samples=10000,seed=0))


if __name__=='__main__':
    summarize()
