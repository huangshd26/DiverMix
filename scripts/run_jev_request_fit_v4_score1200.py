"""Real v4 Score preflight -> cached full1200 scoring -> cache-only replay.

Reads a private credential file into memory; never prints/persists the secret.
The production Score module is frozen. Controls change only rubric length in
separate namespaces and never enter production weights or the target cache.
"""
import argparse
import collections
import concurrent.futures
import copy
import getpass
from importlib.metadata import version
import json
import os
from pathlib import Path
import statistics
import threading
import time

import numpy as np

from jev_dpp_request_fit_v4 import (EvidenceFitRouter, EvidenceFitScorer, decision_weights,
    prepare_score_inputs, CONFIG as SCORE_CONFIG, VERSION, RUBRIC_ID, QUESTION)
from jev_semantic_router import atomic as save, file_sha as sha, digest, finite
from jev_semantic_backend import ContextBudget, JevBackend

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/choice_dpp_request_fit_v4_score1200_crn'
SOURCE=ROOT/'reports/choice_dpp_request_fit_v3_1200_crn'
PARAM=ROOT/'reports/parameter_dpp_v1'
CONFIG=ROOT/'configs/jev_request_fit_v4_temperatures1200.json'
NEW=['scripts/run_jev_request_fit_v4_score1200.py','scripts/run_jev_request_fit_v4_temperatures1200.py',
     'scripts/audit_jev_request_fit_v4_temperatures1200.py','scripts/continue_jev_request_fit_v4_temperatures1200.py',
     'scripts/compare_jev_request_fit_v4_temperatures1200.py','tests/test_jev_request_fit_v4_experiment.py',
     'configs/jev_request_fit_v4_temperatures1200.json']


def read(p):return json.loads(p.read_text())
def stop():
    if (OUT/'stop_requested.json').exists():raise RuntimeError('Own stop requested')


def verify():
    stop();p=read(OUT/'score_protocol.json')
    assert p['rubric_id']==RUBRIC_ID and p['algorithm_version']==VERSION
    for name,value in p['source_sha256'].items():assert sha(ROOT/name)==value,name
    for name,value in p['files'].items():assert sha(OUT/name)==value,name
    return p


def prepare():
    if (OUT/'score_protocol.json').exists():return verify()
    OUT.mkdir(parents=True,exist_ok=True)
    prep=read(ROOT/'reports/jev_request_fit_v4_preparation/audit.json')
    assert prep['passed'] and read(SOURCE/'independent_completion_audit.json')['passed']
    deps=dict(read(SOURCE/'score_protocol.json')['source_sha256'])
    deps.update(prep['implementation_sha256'])
    for name in NEW:deps[name]=sha(ROOT/name)
    for name,value in deps.items():assert sha(ROOT/name)==value,name
    for name in ['requests.json','mapping.json','choices.json','cards.json','pool_metadata.json',
                 'selections.json','reference_rng.json','original_partitions.json']:
        (OUT/name).write_bytes((SOURCE/name).read_bytes())
    selections=read(OUT/'selections.json');mapping=read(OUT/'mapping.json');requests=read(OUT/'requests.json')
    smoke=list(dict.fromkeys([max(selections,key=lambda r:selections[r]['k']),
        max(requests,key=lambda r:len(r['request']))['request_id']]+
        [mapping[t][i] for t,i in [('bbh.navigate',15),('qasc.default',7),('dbpedia_14.dbpedia_14',16),
                                  ('amazon_polarity.amazon_polarity',20),('bbh.web_of_lies',0),('adversarial_qa.droberta',18)]]))
    assert len(smoke)==8
    save(OUT/'api_smoke_requests.json',smoke)
    for name in deps:
        if name.startswith(('scripts/','configs/','tests/')):
            dest=OUT/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
    files=['requests.json','mapping.json','choices.json','cards.json','pool_metadata.json','selections.json',
           'reference_rng.json','original_partitions.json','api_smoke_requests.json']
    p=dict(version='jev-v4-score1200-v1',algorithm_version=VERSION,rubric_id=RUBRIC_ID,
        model='typesafe/jev-1.14',base_url='https://openrouter.ai/api',
        expected_actual_models=read(SOURCE/'routing_audit.json')['actual_models'],
        experiment=read(CONFIG),source_sha256=deps,files={n:sha(OUT/n) for n in files},
        expected_successful_target_calls=16891,extra_scale_control_calls=8,
        transmitted='original request + derived shared operation graph/evidence ceiling + one public card; no gold/outputs',
        retries='up to 3 explicit transient failures only; no retry authentication, credits or model drift')
    save(OUT/'score_protocol.json',p);verify();return p


def environment():
    return dict(sdk_version=version('typesafe-sdk'),numpy_version=np.__version__,
        tokenizer_version=version('tokenizers'),tokenizer_sha256=sha(ROOT/'models/Llama-3.1-8B/tokenizer.json'),
        thread_limits={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']})


def namespace(p,rid,env,control=False):
    return digest(dict(protocol_sha256=sha(OUT/'score_protocol.json'),request_id=rid,environment=env,
                       purpose='rubric_scale_control' if control else 'production_score'))


def client_for(secret,p):
    from typesafe_sdk import TypeSafeClient,RetryPolicy
    return TypeSafeClient(api_key=secret,base_url=p['base_url'],model=p['model'],timeout=60,retry=RetryPolicy(max_retries=0))


def transient(exc):
    text=str(exc).lower()
    if any(x in text for x in ['401','402','403','credit','unauthorized','model version']):return False
    return any(x in text for x in ['timeout','timed out','connection','429','rate limit','500','502','503','504','temporarily'])


def collect(secret='',smoke=False,replay=False):
    p=verify();cards=read(OUT/'cards.json');metadata=read(OUT/'pool_metadata.json');choices=read(OUT/'choices.json')
    selections=read(OUT/'selections.json');requests=read(OUT/'requests.json')
    if smoke:requests=[r for r in requests if r['request_id'] in read(OUT/'api_smoke_requests.json')]
    elif not replay:assert read(OUT/'api_smoke_passed.json')['passed']
    env=environment()
    if (OUT/'api_environment.json').exists():assert env==read(OUT/'api_environment.json')
    else:save(OUT/'api_environment.json',env)
    ids=[r['expert_id'] for r in read(PARAM/'adapter_registry.json')]
    kernel=np.load(PARAM/'parameter_kernel.npy',allow_pickle=False)
    aborted=threading.Event();completed=[];errors=[];started=time.monotonic()
    def work(req):
        if aborted.is_set():return None
        stop();rid=req['request_id'];target=OUT/'decisions'/(rid+'.json')
        client=None if replay else client_for(secret,p)
        try:
            backend=JevBackend(client,OUT/'routing'/rid/'calls',namespace(p,rid,env),
                ContextBudget(ROOT/'models/Llama-3.1-8B/tokenizer.json'),secret,replay or target.exists())
            router=EvidenceFitRouter(backend,cards,kernel,ids,temperature=2.)
            for attempt in range(3):
                try:d=router.route(req['request'],choices[rid]);break
                except Exception as exc:
                    if replay or not transient(exc) or attempt==2:raise
                    time.sleep(1+attempt)
            assert d['dpp']==selections[rid] and backend.actual_model in p['expected_actual_models']
            d.update(request_id=rid,actual_model=backend.actual_model,protocol_sha256=sha(OUT/'score_protocol.json'),
                     **{k:metadata[k] for k in ['pool_sha256','cards_sha256','kernel_sha256']})
            decision_weights(d,metadata,cards)
            if target.exists():assert read(target)==d
            else:
                assert not replay;save(target,d)
            return dict(request_id=rid,actual_model=backend.actual_model,stats=backend.stats())
        finally:
            if client:client.close()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1 if smoke else p['experiment']['score_workers']) as pool:
        futures={pool.submit(work,r):r['request_id'] for r in requests}
        for future in concurrent.futures.as_completed(futures):
            try:
                result=future.result()
                if result:completed.append(result)
            except Exception as exc:
                aborted.set();message=str(exc).replace(secret,'[REDACTED]') if secret else str(exc)
                errors.append(dict(request_id=futures[future],error=message))
            status=dict(complete=False,completed=len(completed),expected=len(requests),errors=errors,
                        replay_only=replay,seconds=time.monotonic()-started)
            save(OUT/('api_smoke_status.json' if smoke else 'routing_status.json'),status)
            if len(completed)%25==0 or errors:print('Score',len(completed),'/',len(requests),'errors',len(errors),flush=True)
    if errors or len(completed)!=len(requests):raise RuntimeError('Score phase incomplete; inspect own status file')
    models={r['actual_model'] for r in completed};assert models==set(p['expected_actual_models'])
    summary=dict(passed=True,complete=True,requests=len(requests),actual_models=sorted(models),
        seconds_this_invocation=time.monotonic()-started,replay_only=replay,
        **{name:sum(r['stats'][field] for r in completed) for name,field in [
            ('successful_api_calls','successful_calls'),('api_attempts','attempts'),('unresolved_attempts','unresolved'),
            ('input_tokens','input_tokens'),('output_tokens','output_tokens'),('score_questions','question_attempts')]},
        protocol_sha256=sha(OUT/'score_protocol.json'))
    save(OUT/('api_smoke_status.json' if smoke else 'routing_status.json'),
         dict(summary,completed=len(requests),expected=len(requests),errors=[]))
    if smoke:return summary
    if replay:save(OUT/'score_replay_audit.json',dict(summary,api_calls_this_invocation=0));return summary
    mixtures={};decisions={}
    for req in requests:
        rid=req['request_id'];path=OUT/'decisions'/(rid+'.json');d=read(path);ix,w=decision_weights(d,metadata,cards)
        mixtures[rid]=dict(indices=ix,weights=w,expert_ids=d['selected_expert_ids'],k=d['k'],scores=d['scores'],
            nonzero_weight_k=d['nonzero_weight_k'],weight_fallback_reason=None,weight_temperature=2.,decision_sha256=sha(path))
        decisions[rid]=sha(path)
    save(OUT/'mixtures.json',mixtures);save(OUT/'routing_manifest.json',dict(mixtures_sha256=sha(OUT/'mixtures.json'),decisions=decisions))
    save(OUT/'routing_audit.json',dict(summary,mixtures_sha256=sha(OUT/'mixtures.json')));return summary


def scale_controls(secret):
    p=verify();env=read(OUT/'api_environment.json');cards=read(OUT/'cards.json');selected=read(OUT/'selections.json')
    requests={r['request_id']:r['request'] for r in read(OUT/'requests.json')}
    candidates=collections.defaultdict(list)
    for rid in read(OUT/'api_smoke_requests.json'):
        d=read(OUT/'decisions'/(rid+'.json'))
        for eid,m in d['evidence_matches'].items():candidates[m['maximum_score']].append((rid,eid))
    assert set(candidates)=={1,2,3,4}
    # Two examples at each ceiling, chosen without reference answers/results.
    controls=[pair for cap in [1,2,3,4] for pair in candidates[cap][:2]];assert len(controls)==8
    rows=[];client=client_for(secret,p)
    try:
        for rid,eid in controls:
            d=read(OUT/'decisions'/(rid+'.json'));_,_,calls=prepare_score_inputs(requests[rid],selected[rid]['expert_ids'],cards)
            payload=copy.deepcopy(calls[eid]);payload['questions'][QUESTION]['criteria']=SCORE_CONFIG['score']['rubric']
            backend=JevBackend(client,OUT/'scale_controls'/rid/'calls',namespace(p,rid,env,True),
                ContextBudget(ROOT/'models/Llama-3.1-8B/tokenizer.json'),secret)
            a=backend.ask(**payload,phase='v4_full_rubric_scale_control')
            assert backend.actual_model in p['expected_actual_models']
            reference=finite(a[QUESTION]['score'],0,4);raw=d['scores'][eid]
            rows.append(dict(request_id=rid,expert_id=eid,ceiling=d['evidence_matches'][eid]['maximum_score'],
                production_score=raw,full_rubric_control_score=reference,absolute_difference=abs(raw-reference)))
    finally:client.close()
    mean=statistics.mean(r['absolute_difference'] for r in rows)
    limit=p['experiment']['smoke']['maximum_control_mean_absolute_score_difference']
    result=dict(passed=mean<=limit,controls=rows,mean_absolute_difference=mean,predeclared_limit=limit,
        interpretation='Engineering guard against large rubric-length scale drift; not correctness or utility calibration.')
    save(OUT/'rubric_scale_preflight.json',result)
    if not result['passed']:raise RuntimeError('Rubric-length scale preflight requires review; full experiment not started')
    return result


def smoke(secret):
    summary=collect(secret,smoke=True)
    cards=read(OUT/'cards.json');values=[];ceilings=set()
    for rid in read(OUT/'api_smoke_requests.json'):
        d=read(OUT/'decisions'/(rid+'.json'));values.extend(d['scores'].values())
        ceilings.update(m['maximum_score'] for m in d['evidence_matches'].values())
        assert d==read(OUT/'decisions'/(rid+'.json'))
    assert ceilings=={1,2,3,4} and len(set(values))>1
    replay=collect(smoke=True,replay=True);assert replay['passed']
    control=scale_controls(secret)
    save(OUT/'api_smoke_passed.json',dict(summary,ceilings_verified=sorted(ceilings),
        cache_replay_passed=True,scale_controls_passed=control['passed'],not_generation_quality_validation=True))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','preflight','api-chain','replay'])
    parser.add_argument('--credential-file',default='/home/huangshd/.config/jev/openrouter_api_key')
    parser.add_argument('--prompt-credential',action='store_true');args=parser.parse_args()
    if args.stage=='prepare':prepare();return
    if args.stage=='replay':collect(replay=True);return
    verify();path=Path(args.credential_file)
    if args.prompt_credential:
        secret=getpass.getpass('OpenRouter credential (hidden, memory only): ').strip()
    else:
        if not path.is_file():raise ValueError('Missing secure credential file; no API calls made')
        if path.stat().st_mode & 0o077:raise ValueError('Credential file must have private permissions 600')
        secret=path.read_text().strip()
    if not secret:raise ValueError('Empty credential file')
    try:
        smoke(secret)
        if args.stage=='preflight':
            save(OUT/'api_terminal.json',dict(passed=True,stage='preflight_only'));return
        collect(secret);collect(replay=True)
        save(OUT/'host_score_passed.json',dict(passed=True,score_protocol_sha256=sha(OUT/'score_protocol.json'),
            new_score=True,credential_copied_or_persisted_by_runner=False))
        save(OUT/'api_terminal.json',dict(passed=True,stage='full_score_and_replay_complete'))
    except Exception as exc:
        message=str(exc).replace(secret,'[REDACTED]')
        save(OUT/'api_terminal.json',dict(passed=False,stage=args.stage,error_type=type(exc).__name__,error=message))
        raise RuntimeError('Real Score phase failed; inspect own redacted api_terminal.json') from None
    finally:secret=''


if __name__=='__main__':main()
