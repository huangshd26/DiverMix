"""Only change native Flash Choice temperature; frozen DPP, weights and generation."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import time
from functools import lru_cache
from kev_local_backend import atomic,digest,ordered_digest,file_sha
import run_jeffan_generation1200 as legacy

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'reports/flash12_temperature1200_v3'
SHARED=BASE/'shared'
OLD=ROOT/'reports/kernel_weight_t075_1200_crn'
FLASH=ROOT/'reports/pplx_generation1200_v1'
CHOICE=ROOT/'reports/pplx_choice_dpp1200_v1'
HISTORY=ROOT/'reports/glide_generation1200_v1/glide'
T0=1.5539092221462472
PROVIDERS={key:dict(temperature=t,method='flash12_choice_'+key+'_dpp_kernel075',gpu=0,label='Flash Choice T='+str(t))
    for key,t in [('t125',1.25),('t100',1.0),('t175',1.75),('t200',2.0)]}
CONTROLS=['pplx','jev']
LABELS=dict(pplx='Flash Choice T=1.553909 (original)',jev='Official Jev',**{k:v['label'] for k,v in PROVIDERS.items()})
CODE=['scripts/flash12_temperature_experiment_v3.py','scripts/run_flash12_temperature1200_v3.py',
    'scripts/continue_flash12_temperature1200_v3.py','scripts/audit_flash12_temperature1200_v3.py',
    'tests/test_flash12_temperature1200_v3.py','scripts/run_glide_generation1200.py',
    'scripts/run_pplx_choice1200.py','scripts/pplx_choice_router.py']+legacy.CODE


def read(path):return json.loads(Path(path).read_text())
def rows(path):return legacy.rows(path)
def stop(out=BASE):
    if (BASE/'stop_requested.json').exists() or (out/'stop_requested.json').exists():raise RuntimeError('Own temperature experiment stop requested')
def ranking(p):return sorted(p,key=lambda e:(-p[e],e))


def calibrate(p,temperature):
    if not math.isfinite(temperature) or temperature<=0:raise ValueError('Positive finite Choice temperature required')
    if not p or any(not math.isfinite(v) or v<=0 for v in p.values()):raise ValueError('Expected original strictly positive native probabilities')
    if abs(math.fsum(p.values())-1)>1e-10:raise ValueError('Original native mass changed')
    if temperature==T0:return dict(p) # Byte-valued identity control, no second normalization.
    z=[math.log(v)*(T0/temperature) for v in p.values()];peak=max(z);a=[math.exp(v-peak) for v in z];den=math.fsum(a)
    result=dict(zip(p,(v/den for v in a)));assert ranking(result)==ranking(p)
    return result


def route(probabilities,K,ids):
    from parameter_dpp_quality_floor import select
    from choice_kernel_weights import compute
    from kernel_weight_temperature import coefficients
    total=math.fsum(probabilities.values());p={e:v/total for e,v in probabilities.items()}
    selected=select(p,K,ids,beta=.95);m=compute(p,K,ids,selected['indices'],'kernel')
    m['weights']=coefficients(m['conditional_novelty'],m['weights'],.75)
    m.update(method_version='flash12-choice-temperature-dpp-kernel075-v1',weight_temperature=.75,selection_logdet=selected['logdet'])
    certificate={k:selected['refined'][k] for k in ['converged','termination','maximum_remaining_gain','neighborhood_evaluations','iterations','log_gain_tolerance']}
    assert certificate['converged'] and certificate['maximum_remaining_gain']<=certificate['log_gain_tolerance']
    return dict(dpp_probabilities=p,mixture=m,selection_certificate=certificate)


def verify_shared(protected=False):
    stop();p=read(SHARED/'experiment.json')
    assert file_sha(BASE/'unit_tests.json')==p['unit_tests_sha256']
    for n,h in p['source_sha256'].items():assert file_sha(ROOT/n)==h,n
    for n,h in p['files'].items():assert file_sha(SHARED/n)==h,n
    if protected:
        for n,h in read(SHARED/'previous_manifest.json')['files'].items():assert file_sha(ROOT/n)==h,n
    return p


def verify(out,protected=False):
    stop(out);p=legacy.verify(out,protected);assert p['calibration_protocol_sha256']==file_sha(SHARED/'experiment.json')
    assert p['choice_temperature']==PROVIDERS[p['provider']]['temperature'];return p


def prepare_shared():
    BASE.mkdir(exist_ok=True);SHARED.mkdir(exist_ok=True)
    if (SHARED/'experiment.json').exists():return verify_shared(True)
    assert read(BASE/'unit_tests.json')['passed'] and read(BASE/'preparation_gate.json')['passed'];hp=legacy.verify(HISTORY,True)
    historical_bytes=sum(f.stat().st_size for f in HISTORY.rglob('*') if f.is_file())
    assert shutil.disk_usage(BASE).free>(256<<20)+4*historical_bytes+(64<<20),'Insufficient measured output budget; no old files deleted'
    assert read(HISTORY.parent/'delivery_manifest.json')['complete'] and read(HISTORY.parent/'independent_audit.json')['passed']
    config=read(ROOT/'configs/pplx_local_choice_v1.json');assert config['expected_model_info']['temperature']==T0
    identity=digest({k:config[k] for k in ['version','provider','expected_model_info','artifact_sha256','base_url','model']})
    question=read(ROOT/'reports/jev_frozen_kernel075_full20_v3/question.json');reqs=read(CHOICE/'requests.json')
    assert reqs==read(OLD/'requests.json')==read(FLASH/'requests.json') and len(reqs)==1200
    protected=dict(read(HISTORY/'previous_manifest.json')['files'])
    for folder in [HISTORY.parent,CHOICE,FLASH,ROOT/'reports/flash12_jev_request_diagnosis_v1']:
        manifest=read(folder/'delivery_manifest.json');assert manifest['passed']
        for name,h in manifest['files'].items():protected[str((folder/name).relative_to(ROOT))]=h
        protected[str((folder/'delivery_manifest.json').relative_to(ROOT))]=file_sha(folder/'delivery_manifest.json')
    controls=read(HISTORY/'controls.json');controls={m:controls[m] for m in CONTROLS}
    source={};cm=read(CHOICE/'delivery_manifest.json')
    for row in reqs:
        rid=row['request_id'];payload=dict(state={'request':row['request']},questions=question)
        path=ROOT/config['cache_root']/identity/ordered_digest(question)/(ordered_digest(payload)+'.json')
        record=read(path);content=dict(record);checksum=content.pop('record_sha256');assert digest(content)==checksum
        assert record['provider_identity']==identity and record['payload']==payload
        prob=record['response']['answers']['order']['probabilities'];assert len(prob)==193 and all(v>0 for v in prob.values())
        decision=CHOICE/'decisions'/(rid+'.json');assert file_sha(decision)==cm['files']['decisions/'+rid+'.json']
        assert read(decision)['raw_choice']['probabilities']==prob
        assert calibrate(prob,T0)==prob
        source[rid]=dict(cache_reference=str(path.relative_to(ROOT)),cache_sha256=file_sha(path),record_sha256=checksum,
            original_decision_reference=str(decision.relative_to(ROOT)),original_decision_sha256=file_sha(decision))
        protected[str(path.relative_to(ROOT))]=file_sha(path)
    # Retain the frozen preparation attempt and the original-BLAS2 equivalence proof.
    prior=ROOT/'reports/flash12_temperature1200_v1'
    for path in prior.rglob('*'):
        if path.is_file() and not path.name.endswith('.lock'):protected[str(path.relative_to(ROOT))]=file_sha(path)
    prior2=ROOT/'reports/flash12_temperature1200_v2'
    for path in prior2.rglob('*'):
        if path.is_file() and not path.name.endswith('.lock'):protected[str(path.relative_to(ROOT))]=file_sha(path)
    for n,h in protected.items():assert file_sha(ROOT/n)==h,n
    for name in ['requests.json','mapping.json','reference_rng.json','original_partitions.json']:
        shutil.copyfile(OLD/name,SHARED/name) # Preserve exact bytes, including the RNG reference.
    atomic(SHARED/'controls.json',controls);atomic(SHARED/'source_choices.json',source)
    atomic(SHARED/'previous_manifest.json',dict(files=protected))
    atomic(SHARED/'request_index.json',{legacy.request_key(r['request']):r['request_id'] for r in reqs})
    atomic(SHARED/'base_generation_protocol.json',hp)
    sharedfiles=['requests.json','mapping.json','reference_rng.json','original_partitions.json','controls.json','source_choices.json',
        'previous_manifest.json','request_index.json','base_generation_protocol.json']
    profile=dict(base_model_info=config['expected_model_info'],base_provider_identity=identity,question_sha256=file_sha(ROOT/'reports/jev_frozen_kernel075_full20_v3/question.json'),
        native_temperature=T0,precision='FP64 recalibration of unchanged native BF16 outputs',transform='normalize(exp(log(p_native)*T_native/T_new))')
    atomic(SHARED/'experiment.json',dict(version='flash12-choice-temperature-only1200-v3',requests=1200,families=20,subsets=24,experts=193,
        providers=PROVIDERS,profile=profile,physical_GPU=0,new_formal_generations=4800,original_temperature_generations_reused=1200,
        DPP=dict(rho=16,eta=1,beta=.95,weight_temperature=.75),changes=['Choice temperature only'],
        prompt_changed=False,expert_cards_changed=False,rankings_changed=False,new_choice_API_calls=0,official_API_calls=0,
        unit_tests_sha256=file_sha(BASE/'unit_tests.json'),preparation_gate_sha256=file_sha(BASE/'preparation_gate.json'),
        original1200_reused_exploratory=True,source_sha256={n:file_sha(ROOT/n) for n in CODE},
        files={n:file_sha(SHARED/n) for n in sharedfiles},created_unix=time.time()))
    for n in CODE:
        target=SHARED/'code_snapshot'/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,target)
    return verify_shared(True)


@lru_cache(maxsize=1)
def source_index():return read(SHARED/'source_choices.json')


def source_probabilities(rid):
    source=source_index()[rid];path=ROOT/source['cache_reference'];assert file_sha(path)==source['cache_sha256']
    record=read(path);value=dict(record);checksum=value.pop('record_sha256');assert digest(value)==checksum==source['record_sha256']
    return record['response']['answers']['order']['probabilities'],source


def baseline_gate(K,ids):
    if (SHARED/'baseline_replay_gate.json').exists():assert read(SHARED/'baseline_replay_gate.json')['passed'];return
    reqs=read(SHARED/'requests.json');sources=read(SHARED/'source_choices.json')
    special=max(sources,key=lambda rid:read(ROOT/sources[rid]['original_decision_reference'])['mixture']['k'])
    gates=list(dict.fromkeys([reqs[i]['request_id'] for i in [0,600,1199]]+[special]))
    import numpy as np
    comparisons=[]
    for rid in gates:
        p,src=source_probabilities(rid);got=route(calibrate(p,T0),K,ids)['mixture'];old=read(ROOT/src['original_decision_reference'])['mixture']
        for key in ['indices','expert_ids','quality_squared']:assert got[key]==old[key],(rid,key)
        errors={key:float(np.max(np.abs(np.asarray(got[key])-np.asarray(old[key])))) for key in ['weights','conditional_novelty']}
        assert max(errors.values())<1e-14,(rid,errors)
        assert np.array_equal(np.asarray(got['weights'],dtype=np.float32),np.asarray(old['weights'],dtype=np.float32)),rid
        comparisons.append(dict(request_id=rid,indices_exact=True,quality_exact=True,float64_errors=errors,actual_pool_float32_weights_bitwise_equal=True))
    atomic(SHARED/'baseline_replay_gate.json',dict(passed=True,requests=gates,native_T0_probability_identity_all1200=True,
        DPP_sets_exact=True,weight_float64_absolute_tolerance=1e-14,actual_generation_float32_coefficients_bitwise_equal=True,
        generation_pool_cast_evidence='Frozen logo_bf16_runtime.Pool.tensors converts weights to torch.float32 before foldingBF16 banks.',comparisons=comparisons,new_GPU_calls=0))


def prepare_provider(provider):
    import numpy as np
    experiment=verify_shared();out=BASE/provider;out.mkdir(exist_ok=True)
    if (out/'protocol.json').exists():return verify(out)
    K=np.load(ROOT/'reports/parameter_dpp_v1/parameter_kernel.npy');ids=[r['expert_id'] for r in read(ROOT/'reports/parameter_dpp_v1/adapter_registry.json')]
    baseline_gate(K,ids);config=PROVIDERS[provider];temperature=config['temperature']
    profile=dict(experiment['profile'],temperature=temperature,calibration_protocol_sha256=file_sha(SHARED/'experiment.json'))
    identity=digest(profile);reqs=read(SHARED/'requests.json');start=time.monotonic();paths={};counts=[];maxerr=0.
    for index,row in enumerate(reqs):
        stop();rid=row['request_id'];target=out/'decisions'/(rid+'.json')
        p,src=source_probabilities(rid);new=calibrate(p,temperature)
        independent=np.power(np.asarray(list(p.values()),dtype=np.float64),T0/temperature);independent/=independent.sum()
        maxerr=max(maxerr,float(np.max(np.abs(independent-np.asarray(list(new.values()))))));assert maxerr<1e-12
        if target.exists():
            saved=read(target);assert saved['provider_identity']==identity and saved['raw_choice']['probabilities']==new
        else:
            routed=route(new,K,ids)
            atomic(target,dict(request_id=rid,request_sha256=digest(row['request']),provider_identity=identity,
                choice_temperature=temperature,native_choice_temperature=T0,source_native_cache=src,
                raw_choice=dict(probabilities=new),**routed,calibration_protocol_sha256=file_sha(SHARED/'experiment.json')))
        saved=read(target);m=saved['mixture'];assert (m['rho'],m['eta'],m['beta'],m['weight_temperature'])==(16,1,.95,.75)
        paths[str(target.relative_to(out))]=file_sha(target);counts.append(m['k'])
        if (index+1)%20==0 or index==0:
            atomic(out/'routing_status.json',dict(stage='recalibrating_and_frozen_DPP',completed=index+1,expected=1200,temperature=temperature,elapsed_seconds=time.monotonic()-start,last_k=m['k']))
            print('TEMPERATURE_ROUTING',provider,index+1,'/1200',flush=True)
    for name in ['requests.json','mapping.json','reference_rng.json','original_partitions.json','controls.json','previous_manifest.json','request_index.json']:
        if not (out/name).exists():os.link(SHARED/name,out/name)
    atomic(out/'routing_manifest.json',dict(files=paths,calibration_protocol_sha256=file_sha(SHARED/'experiment.json')))
    atomic(out/'routing_audit.json',dict(passed=True,requests=1200,temperature=temperature,k_mean=statistics.mean(counts),k_min=min(counts),k_max=max(counts),
        all193_ranks_unchanged=True,independent_probability_max_error=maxerr,DPP_and_dynamic_weight_parameters_unchanged=True,new_choice_calls=0))
    hp=read(SHARED/'base_generation_protocol.json');p=read(OLD/'protocol.json')
    localfiles=['requests.json','mapping.json','reference_rng.json','original_partitions.json','controls.json','previous_manifest.json','request_index.json','routing_manifest.json','routing_audit.json']
    protocol=dict(hp,version='flash12-choice-temperature-only-final-generation1200-v3',provider=provider,methods=[config['method']],
        datasets=p['datasets'],families=p['families'],samples=p['samples'],data_root=p['data_root'],data_sha256=p['data_sha256'],generation=p['generation'],
        formal_generations=1200,physical_gpu=0,source_choice_provider='Flash v1.2',choice_provider_identity=identity,choice_model_profile=profile,
        choice_temperature=temperature,native_choice_temperature=T0,controls_reused=CONTROLS,
        calibration_protocol_sha256=file_sha(SHARED/'experiment.json'),source_choice_protocol_sha256=file_sha(CHOICE/'protocol.json'),
        source_choice_complete_sha256=file_sha(CHOICE/'choice_complete.json'),choices_reused=True,new_choice_calls=0,official_api_calls=0,
        disk_reserve_bytes=256<<20,disk_policy='Retain256MiB; four matched historical-size outputs budgeted; preserve all old files.',
        source_sha256=dict(hp['source_sha256'],**experiment['source_sha256']),files={n:file_sha(out/n) for n in localfiles})
    atomic(out/'protocol.json',protocol);verify(out)
    atomic(out/'ready.json',dict(passed=True,protocol_sha256=file_sha(out/'protocol.json'),requests=1200,temperature=temperature,completed_unix=time.time()))


def routing_all():
    from concurrent.futures import ProcessPoolExecutor
    verify_shared(True)
    # Run the shared native-T0 gate once before independent temperature workers.
    import numpy as np
    K=np.load(ROOT/'reports/parameter_dpp_v1/parameter_kernel.npy');ids=[r['expert_id'] for r in read(ROOT/'reports/parameter_dpp_v1/adapter_registry.json')]
    baseline_gate(K,ids)
    with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(prepare_provider,PROVIDERS))
    verify_shared(True);atomic(BASE/'routing_complete.json',dict(passed=True,requests=4800,temperatures=[v['temperature'] for v in PROVIDERS.values()],new_choice_calls=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','route']);args=parser.parse_args()
    if args.stage=='prepare':prepare_shared()
    else:routing_all()
