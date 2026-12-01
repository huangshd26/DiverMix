"""Independent raw v4 response/evidence, temperature and generated-token audit."""
import argparse
import collections
import hashlib
import json
import math
import struct

import numpy as np

import run_jev_request_fit_v4_temperatures1200 as run
from run_jev_request_fit_v4_score1200 import namespace
from jev_dpp_request_fit_v4 import prepare_score_inputs, QUESTION, VERSION, RUBRIC_ID
from jev_semantic_router import digest,validate_response

ROOT,OUT,SOURCE=run.ROOT,run.OUT,run.SOURCE
read,sha=run.read,run.sha


def configure(t):
    global OUT
    run.configure(t);OUT=run.OUT


def routing():
    p=run.verify();q=read(SOURCE/'score_protocol.json');env=read(SOURCE/'api_environment.json')
    assert read(SOURCE/'api_smoke_passed.json')['passed'] and read(SOURCE/'rubric_scale_preflight.json')['passed']
    cards=read(OUT/'cards.json');mixtures=read(OUT/'mixtures.json');reference=read(OUT/'selections.json')
    models=set();calls=0;max_error=0.;ceilings=collections.Counter()
    manifest=read(SOURCE/'routing_manifest.json')
    for request in read(OUT/'requests.json'):
        rid=request['request_id'];m=mixtures[rid];selected=m['expert_ids'];path=SOURCE/'decisions'/(rid+'.json');d=read(path)
        assert sha(path)==m['source_score_decision_sha256']==manifest['decisions'][rid]
        assert d['algorithm_version']==VERSION and d['rubric_id']==RUBRIC_ID
        assert d['protocol_sha256']==sha(SOURCE/'score_protocol.json')
        assert d['request']==request['request'] and d['request_sha256']==digest(request['request'])
        assert d['dpp']==reference[rid] and m['indices']==reference[rid]['indices'] and selected==reference[rid]['expert_ids']
        contract,matches,payloads=prepare_score_inputs(request['request'],selected,cards)
        assert d['request_semantics']==contract and d['evidence_matches']==matches
        ns=namespace(q,rid,env);scores={};payload_hashes={}
        for file in (SOURCE/'routing'/rid/'calls').glob('*.json'):
            if '.attempt-' in file.name or file.name=='actual_model.json':continue
            record=read(file);payload=record['payload'];eid=payload['state']['target_expert']['expert_id'];raw=record['response']
            assert record['namespace']==ns and record['phase']=='evidence_fit_v4'
            assert file.stem==digest(dict(namespace=ns,payload=payload))
            assert eid in selected and eid not in scores and payload==payloads[eid]
            answers=validate_response(raw,payload['questions'],d['actual_model'])
            cap=matches[eid]['maximum_score'];score=answers[QUESTION]['score']
            assert 0<=score<=cap and len(payload['questions'][QUESTION]['criteria'])==cap+1
            scores[eid]=score;payload_hashes[eid]=digest(payload);models.add(raw['model']);calls+=1;ceilings[cap]+=1
        assert scores==m['scores']==d['scores'] and set(scores)==set(selected)
        assert payload_hashes==d['target_payload_sha256']
        z=np.asarray([scores[e] for e in selected],dtype=np.float64)
        expected=np.exp(z/run.TEMPERATURE-np.logaddexp.reduce(z/run.TEMPERATURE));actual=np.asarray(m['weights'])
        source_expected=np.exp(z/2.-np.logaddexp.reduce(z/2.))
        assert np.allclose([d['weights'][e] for e in selected],source_expected,atol=1e-14,rtol=1e-12)
        assert d['temperature']==2. and m['weight_temperature']==run.TEMPERATURE
        assert np.allclose(actual,expected,atol=1e-14,rtol=1e-12) and math.isclose(math.fsum(actual),1.,abs_tol=1e-12)
        max_error=max(max_error,float(abs(actual-expected).max()))
    assert calls==16891 and len(mixtures)==1200 and models==set(q['expected_actual_models'])
    result=dict(passed=True,requests=1200,unique_single_target_calls=calls,actual_models=sorted(models),
        new_api_calls=0,weight_temperature=run.TEMPERATURE,ceilings_verified=dict(ceilings),
        raw_api_scores_and_same_dpp_members_verified=True,independent_softmax_max_error=max_error,
        score_protocol_sha256=sha(SOURCE/'score_protocol.json'),protocol_sha256=sha(OUT/'protocol.json'))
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
    assert count==21600 and offsets==1200
    result=dict(passed=True,records_independently_redecoded_rescored=count,sampling_starts_verified=offsets,
        recomputed_totals=totals,protocol_sha256=sha(OUT/'protocol.json'))
    run.save(OUT/'independent_completion_audit.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--final',action='store_true')
    parser.add_argument('--temperature',type=float,required=True,choices=run.TEMPERATURES)
    args=parser.parse_args();configure(args.temperature)
    if args.final:final()
    else:print(json.dumps(routing()),flush=True)
