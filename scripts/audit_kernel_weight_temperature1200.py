"""Independent Schur/temperature audit and all-token Tw1 repeat control."""
import argparse
import collections
import hashlib
import json
import math
import struct
from pathlib import Path
import numpy as np
import run_kernel_weight_temperature1200 as run
ROOT,SOURCE=run.ROOT,run.SOURCE
OUT=run.OUT
read,sha=run.read,run.sha

def configure(t):
 global OUT
 run.configure(t);OUT=run.OUT

def routing():
 p=run.verify();mixes=read(OUT/'mixtures.json');ref=read(run.REFERENCE/'mixtures.json')
 K=np.load(run.PARAM/'parameter_kernel.npy',allow_pickle=False);maxerr=0.;count=0;reference_mix_sha=sha(run.REFERENCE/'mixtures.json')
 for rid,m in mixes.items():
  source=ref[rid];ix=source['indices'];sub=K[np.ix_(ix,ix)];v=[]
  assert m['indices']==ix and m['expert_ids']==source['expert_ids'] and m['k']==source['k']
  assert m['conditional_novelty']==source['conditional_novelty'] and 'scores' not in m
  for j in range(len(ix)):
   other=[z for z in range(len(ix)) if z!=j]
   v.append(1-float(sub[j,other]@np.linalg.solve(sub[np.ix_(other,other)],sub[other,j])) if other else 1.)
  v=np.array(v);z=(np.log(v)-np.log1p(v))/run.TEMPERATURE
  weights=np.exp(z-np.logaddexp.reduce(z));actual=np.array(m['weights'])
  maxerr=max(maxerr,float(abs(actual-weights).max()));assert np.allclose(actual,weights,atol=1e-13,rtol=1e-11)
  assert m['source_kernel_mixture_sha256']==reference_mix_sha
  if run.TEMPERATURE==1.:assert m['weights']==source['weights']
  assert min(actual)>0 and math.isclose(math.fsum(actual),1.,abs_tol=1e-12);count+=len(ix)
 assert len(mixes)==1200 and count==16891
 result=dict(passed=True,requests=1200,members=count,weight_temperature=run.TEMPERATURE,new_api_calls=0,
  same_exact_dpp_members_and_novelty=True,no_score_inputs=True,independent_schur_temperature_max_error=maxerr,
  T1_exact_old_coefficients=(True if run.TEMPERATURE==1. else None),protocol_sha256=sha(OUT/'protocol.json'))
 run.save(OUT/'independent_routing_audit.json',result);return result

def final():
    import torch
    from transformers import AutoTokenizer
    from jev_replaced20_scoring import score
    routing();p=run.verify(True);summary=read(OUT/'summary.json')
    assert summary['complete'] and read(OUT/'completion_audit.json')['passed']
    tok=AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B',local_files_only=True)
    mapping=read(OUT/'mapping.json');refs=read(OUT/'reference_rng.json');mixtures=read(OUT/'mixtures.json')
    count=offsets=0;totals={}
    for method in p['comparison_methods']:
        root=ROOT/p['method_roots'][method];ph=sha(root/'protocol.json');previous=None
        active=list(range(193)) if method.startswith('logo_') else [];family=collections.defaultdict(list)
        for task in p['datasets']:
            path=root/method/task;meta=read(path/'complete.json')
            data=run.rows(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl');records=run.rows(path/'records.jsonl')
            old_kernel=run.rows(run.REFERENCE/run.KERNEL_METHOD/task/'records.jsonl') if run.TEMPERATURE==1. else None
            assert len(data)==len(records)==50 and meta['protocol_sha256']==ph
            assert meta['predecessor_end_state_sha256']==previous;previous=meta['end_state_sha256']
            assert sha(path/'records.jsonl')==meta['records_sha256'] and sha(path/'end_state.pt')==meta['end_state_sha256']
            values=[]
            for i,(r,g) in enumerate(zip(records,data)):
                rid=mapping[task][i];assert r['index']==i
                assert r['probe_active' if method.startswith('logo_') else 'previous_active']==active
                decoded=tok.decode(r['output_tokens'],skip_special_tokens=True).strip();sc=score(decoded,g['completion'],task)
                assert r['prediction']==sc['scored_text'] and r['score']==sc['primary']
                ids=np.asarray(tok.encode(g['context'],truncation=True,max_length=2048),dtype=np.int64)
                assert len(ids)==r['input_tokens'] and hashlib.sha256(ids.tobytes()).hexdigest()==r['input_ids_sha256']
                assert r['generated_tokens']==len(r['output_tokens'])<=256
                if method==run.METHOD:
                    assert r['indices']==mixtures[rid]['indices'] and r['weights']==mixtures[rid]['weights']
                    ref=refs['requests'][rid];assert r['rng_seed']==0 and r['rng_start_offset']==ref['start_offset']
                    assert r['rng_end_offset']==ref['start_offset']+4*r['generated_tokens'];offsets+=1
                    if run.TEMPERATURE==1.:
                        for key in ['output_tokens','prediction','score','indices','weights','input_ids_sha256','rng_start_offset','rng_end_offset']:
                            assert r[key]==old_kernel[i][key],(task,i,key,'T1 repeat')
                active=r['indices'];values.append(float(sc['primary']));count+=1
            assert math.isclose(sum(values)/50,meta['average'],abs_tol=1e-12)
            family[p['families'][task]].append(sum(values)/50)
            checkpoint=torch.load(path/'end_state.pt',map_location='cpu',weights_only=True)
            assert checkpoint['method']==method and checkpoint['active']==active and checkpoint['protocol_sha256']==ph
            if method==run.METHOD:
                assert struct.unpack('<QQ',bytes(checkpoint['cuda_rng'].tolist()))==(0,records[-1]['rng_end_offset'])
                assert checkpoint['cpu_rng'].tolist()==refs['cpu_rng_state']
        f={name:sum(v)/len(v) for name,v in family.items()};assert len(f)==20
        totals[method]=dict(macro=sum(f.values())/20,
            same_source=sum(v for n,v in f.items() if not n.startswith('bbh.'))/12,
            bbh=sum(v for n,v in f.items() if n.startswith('bbh.'))/8)
        for key,value in totals[method].items():assert abs(summary['totals'][method][key]-value)<1e-12
    assert count==32400 and offsets==1200
    result=dict(passed=True,records_independently_redecoded_rescored=count,sampling_starts_verified=offsets,
        recomputed_totals=totals,T1_new_generations_tokens_identical=(1200 if run.TEMPERATURE==1. else None),protocol_sha256=sha(OUT/'protocol.json'))
    run.save(OUT/'independent_completion_audit.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--temperature',type=float,required=True,choices=run.TEMPERATURES)
 parser.add_argument('--final',action='store_true');args=parser.parse_args();configure(args.temperature)
 if args.final:final()
 else:print(json.dumps(routing()),flush=True)
