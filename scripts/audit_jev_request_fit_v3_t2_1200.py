"""Independent raw Score provenance and complete token/metric audit for v3."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

import run_jev_request_fit_v3_t2_1200 as run
from jev_dpp_request_fit_router import RUBRIC_EN, SCORE_EN, VERSION, RUBRIC_ID
from jev_request_contract import extract_request_contract
from jev_semantic_router import COMMON_RULES_EN, digest, validate_response

ROOT,OUT,SOURCE = run.ROOT,run.OUT,run.SOURCE
read,sha = run.read,run.sha


def routing():
    p=run.verify();q=read(SOURCE/'score_protocol.json');env=read(SOURCE/'api_environment.json')
    assert read(SOURCE/'score_replay_audit.json')['passed'] and read(SOURCE/'host_score_passed.json')['passed']
    cards=read(OUT/'cards.json');mixtures=read(OUT/'mixtures.json');reference=read(OUT/'selections.json')
    models=set();calls=0;max_error=0.
    for request in read(OUT/'requests.json'):
        rid=request['request_id'];m=mixtures[rid];selected=m['expert_ids'];path=SOURCE/'decisions'/(rid+'.json');d=read(path)
        assert sha(path)==m['source_score_decision_sha256']==read(SOURCE/'routing_manifest.json')['decisions'][rid]
        assert d['algorithm_version']==VERSION and d['rubric_id']==RUBRIC_ID
        assert d['protocol_sha256']==sha(SOURCE/'score_protocol.json')
        assert d['request']==request['request'] and d['request_sha256']==digest(request['request'])
        assert d['dpp']==reference[rid] and m['indices']==reference[rid]['indices'] and selected==reference[rid]['expert_ids']
        contract=extract_request_contract(request['request'])
        assert d['request_contract']==contract and d['request_contract_sha256']==digest(contract)
        namespace=digest(dict(protocol_sha256=sha(SOURCE/'score_protocol.json'),request_id=rid,environment=env))
        scores={};payload_hashes={}
        for file in (SOURCE/'routing'/rid/'calls').glob('*.json'):
            if '.attempt-' in file.name or file.name=='actual_model.json':continue
            record=read(file);payload=record['payload'];questions=payload['questions'];state=payload['state'];raw=record['response']
            assert record['namespace']==namespace and record['phase']=='score_request_fit_v3'
            assert file.stem==digest(dict(namespace=namespace,payload=payload))
            assert set(state)=={'request','request_contract','target_expert'} and len(questions)==1
            expert=state['target_expert'];eid=expert['expert_id']
            assert eid in selected and eid not in scores
            assert expert==dict(expert_id=eid,description=cards[eid]['description'])
            assert state['request']==request['request'] and state['request_contract']==contract
            assert questions=={'request_fit':dict(type='score',criteria=RUBRIC_EN,
                instructions=COMMON_RULES_EN+f' Protocol: {VERSION}. '+'The only target is target_expert in state. '+SCORE_EN)}
            answers=validate_response(raw,questions,d['actual_model'])
            scores[eid]=answers['request_fit']['score'];payload_hashes[eid]=digest(payload)
            models.add(raw['model']);calls+=1
        assert scores==m['scores']==d['scores'] and set(scores)==set(selected)
        assert payload_hashes==d['target_payload_sha256']
        z=np.asarray([scores[e] for e in selected],dtype=np.float64)
        expected=np.exp(z/2.-np.logaddexp.reduce(z/2.));actual=np.asarray(m['weights'])
        assert m['weight_temperature']==2. and d['temperature']==1.
        t1_expected=np.exp(z-np.logaddexp.reduce(z))
        assert np.allclose([d['weights'][e] for e in selected],t1_expected,atol=1e-14,rtol=1e-12)
        assert np.allclose(actual,expected,atol=1e-14,rtol=1e-12)
        assert math.isclose(math.fsum(actual),1.,abs_tol=1e-12)
        max_error=max(max_error,float(abs(actual-expected).max()))
    assert calls==16891 and len(mixtures)==1200 and models==set(q['expected_actual_models'])
    result=dict(passed=True,requests=1200,unique_single_target_calls=calls,actual_models=sorted(models),
        new_api_calls=0,weight_temperature=2.,full_requests_and_contracts_verified=True,no_other_expert_or_choice_visible=True,
        raw_api_scores_and_same_dpp_members_verified=True,independent_softmax_max_error=max_error,
        score_protocol_sha256=sha(SOURCE/'score_protocol.json'),protocol_sha256=sha(OUT/'protocol.json'))
    run.save(OUT/'independent_routing_audit.json',result)
    return result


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
    assert count==20400 and offsets==1200
    result=dict(passed=True,records_independently_redecoded_rescored=count,sampling_starts_verified=offsets,
        recomputed_totals=totals,protocol_sha256=sha(OUT/'protocol.json'))
    run.save(OUT/'independent_completion_audit.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--final',action='store_true');args=parser.parse_args()
    if args.final:final()
    else:print(json.dumps(routing()),flush=True)
