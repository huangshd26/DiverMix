"""Uniform FLA-only full20 variant. Never mix native/reference Choice caches."""
import argparse
import concurrent.futures
import gc
import sys
from flash12_t175_full20 import *
import flash12_t175_full20 as frozen

ORIGINAL=OUT
OUT=ROOT/'reports/flash12_t175_fla_full20_v1'
QUALITY=ROOT/'reports/flash12_fla_only_v1/quality1200'
METHOD='flash12_t175_fla_choice_dpp_kernel075'
CODE=['scripts/flash12_t175_fla_full20_v1.py','scripts/continue_flash12_t175_fla_full20_v1.py',
      'deploy/pplx_fla_only_v1/adapter.py']


def verify():
    stop();p=read(OUT/'protocol.json')
    for name,h in p['source_sha256'].items():assert file_sha(ROOT/name)==h,name
    for name,h in p['files'].items():assert file_sha(OUT/name)==h,name
    return p


def stop():
    assert not (OUT/'stop_requested.json').exists(),'Own FLA full20 stop requested'
    assert shutil.disk_usage(OUT).free>(512<<20),'Preserve results: disk reserve reached'


def validate(c,key,qhash):
    p=frozen.validate_choice(c,key,qhash)
    profile=read(OUT/'native_profile.json')
    assert c['choice_provider_identity']==profile['backend_identity']
    assert c['FLA_only'] is True
    return p


def bind():
    frozen.OUT=OUT;frozen.METHOD=METHOD;frozen.ALL=frozen.BASELINES+[METHOD]
    frozen.verify=verify;frozen.stop=stop


def prepare():
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():return verify()
    original=read(ORIGINAL/'protocol.json')
    for name,h in original['source_sha256'].items():assert file_sha(ROOT/name)==h,name
    for name,h in original['files'].items():assert file_sha(ORIGINAL/name)==h,name
    assert read(QUALITY/'summary.json')['complete']
    assert read(QUALITY.parent/'validation_review_v1.json')['passed']
    profile=read(QUALITY/'choice_profile.json')
    assert profile['question_ordered_sha256']==ordered_digest(read(ORIGINAL/'question.json'))
    names=['requests.jsonl','mapping.json','reference_rng.json','reference_rng_cpu.json','baseline_sources.json',
           'baseline_manifest.json','question.json','unique_choice_inputs.jsonl','protected_sources.json']
    for name in names:shutil.copyfile(ORIGINAL/name,OUT/name)
    bykey={j['choice_key']:j['request'] for j in rows(OUT/'unique_choice_inputs.jsonl')}
    reuse={};manifest=read(QUALITY/'choice_complete.json')['files']
    (OUT/'native_choices').mkdir(exist_ok=True)
    for r in read(QUALITY/'requests.json'):
        key=text_key(r['request']);assert bykey[key]==r['request']
        source=QUALITY/'choices'/(key+'.json');assert file_sha(source)==manifest[source.name]
        raw=read(source);content=dict(raw);assert content.pop('record_sha256')==digest(content)
        assert raw['provider_identity']==profile['identity'] and raw['choice_key']==key
        reuse[key]=dict(old_request_id=r['request_id'],source=str(source.relative_to(ROOT)),sha256=file_sha(source))
        record=dict(choice_key=key,native_probabilities=raw['probabilities'],native_logits=raw['native_logits'],
            question_ordered_sha256=profile['question_ordered_sha256'],native_temperature=T0,
            revision=profile['model_revision'],reused=True,FLA_only=True,choice_provider_identity=profile['identity'],
            usage=dict(input_tokens=raw['input_tokens'],output_tokens=0,sequences=1),
            input_ids_sha256=raw['input_ids_sha256'],seconds=raw['seconds'],
            peak_allocated_bytes=raw['peak_allocated_bytes'],peak_reserved_bytes=raw['peak_reserved_bytes'],
            source_fla_cache_sha256=file_sha(source))
        record['record_sha256']=digest(record)
        target=OUT/'native_choices'/(key+'.json')
        if target.exists():assert read(target)==record
        else:atomic(target,record)
    assert len(reuse)==1200
    atomic(OUT/'reused_choices.json',reuse)
    atomic(OUT/'native_profile.json',dict(version='uniform-FLA-only-full20-v1',backend_identity=profile['identity'],
        quality_profile=profile,quality_profile_sha256=file_sha(QUALITY/'choice_profile.json'),
        full_input=True,only_GPU0=True,reference_backend_results_reused=False))
    names+=['reused_choices.json','native_profile.json']
    sources=dict(original['source_sha256']);sources.update({n:file_sha(ROOT/n) for n in CODE})
    for n in ['choice_profile.json','choice_complete.json','summary.json']:
        sources[str((QUALITY/n).relative_to(ROOT))]=file_sha(QUALITY/n)
    sources[str((QUALITY.parent/'validation_review_v1.json').relative_to(ROOT))]=file_sha(QUALITY.parent/'validation_review_v1.json')
    for path in [ORIGINAL/'choice_length_order_v1.json',QUALITY/'protocol.json',QUALITY/'routing_manifest.json']:
        sources[str(path.relative_to(ROOT))]=file_sha(path)
    p=dict(original,version='flash12-t175-FLA-only-full20-v1',methods=[METHOD],comparison_methods=BASELINES+[METHOD],
        native_image=profile['image'],native_backend='FLA-only 0.5.2',choice_provider_identity=profile['identity'],
        only_changed_method='Uniform FLA-only BF16 Choice -> frozen T1.75 calibration/DPP/dynamic weights -> frozen full20 generation',
        reference_native_results_reused=0,expected_new_native_choices=53820,reused_native_choices=1200,
        source_sha256=sources,files={n:file_sha(OUT/n) for n in names},created_unix=time.time(),
        validation_limitation='Repeated1200/single-seed: FLA macro55.9667 vs native56; not proven lossless or noninferior',
        previous_reference_experiment=str(ORIGINAL.relative_to(ROOT)),full_request_RNG_unchanged=True)
    atomic(OUT/'protocol.json',p)
    atomic(OUT/'generation_lifetime_amendment.json',dict(
        generation_wrapper_sha256=file_sha(ROOT/'scripts/flash12_t175_full20_generation.py'),
        scientific_protocol_sha256=file_sha(OUT/'protocol.json'),original_generation_image=p['inference_image'],
        only_added_gc_and_empty_cache_between_models=True))
    for name in CODE:
        target=OUT/'code_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    atomic(OUT/'choice_status.json',dict(stage='prepared',completed=1200,expected=55020,remaining=53820,
        physical_gpu=0,FLA_only=True,updated_unix=time.time()))
    return verify()


def native():
    import torch
    verify();assert os.environ['JEV_PHYSICAL_GPU']=='0' and torch.cuda.device_count()==1
    assert os.environ['FLA_TRIL_PRECISION']=='ieee'
    profile=read(OUT/'native_profile.json');backend=profile['backend_identity']
    manifest=read(ROOT/'models/pplx-decider-flash-v1.2/download_manifest.json')
    for item in manifest['weights']:assert file_sha(Path('/model')/item['file'])==item['sha256']
    for n,h in manifest['native_file_sha256'].items():assert file_sha(Path('/model')/n)==h
    sys.path.insert(0,'/model/source/src');sys.path.insert(0,str(ROOT/'deploy/pplx_fla_only_v1'))
    from pplx_decider import Decider
    from adapter import install
    model=Decider.from_pretrained('/model',device='cuda',fast=False,max_length=65536,cpu_threads=8)
    adapter=install();question=read(OUT/'question.json');qhash=ordered_digest(question)
    jobs=rows(OUT/'unique_choice_inputs.jsonl');index={j['choice_key']:j for j in jobs}
    def forward(j):
        payload=dict(state={'request':j['request']},questions=question);chunks=model.encoder.plan(payload,65536);assert len(chunks)==1
        before=adapter.calls;torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        logits=model.reference_logits(chunks)[0][0];torch.cuda.synchronize()
        seconds=time.monotonic()-start;assert adapter.calls-before==24
        response=model._respond(payload,{'order':logits},chunks,T0)
        return dict(native_probabilities=response['answers']['order']['probabilities'],native_logits=logits,usage=response['usage'],
            seconds=seconds,input_ids_sha256=hashlib.sha256(chunks[0].input_ids.numpy().tobytes()).hexdigest(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    # Three task representatives plus the maximum-length input must reproduce validated FLA exactly.
    gate=[];probe=read(QUALITY.parent/'probe.json')['cases'];chosen=[probe[i] for i in [0,1,14]]
    for c in chosen:
        got=forward(index[c['choice_key']]);assert got['native_probabilities']==c['probabilities']
        assert got['input_ids_sha256']==c['input_ids_sha256']
        gate.append(c['choice_key'])
    atomic(OUT/'runtime_gate.json',dict(passed=True,requests=gate,includes_longest_42530=True,
        FLA_probabilities_and_input_ids_exact=True,dispatch=adapter.stats()))
    done=0;pending=[]
    for j in jobs:
        path=OUT/'native_choices'/(j['choice_key']+'.json')
        if path.exists():validate(read(path),j['choice_key'],qhash);done+=1
        else:pending.append(j)
    order=read(ORIGINAL/'choice_length_order_v1.json')['keys'];assert set(order)==set(index)
    rank={k:i for i,k in enumerate(order)};pending.sort(key=lambda j:rank[j['choice_key']])
    initial=done;start=time.monotonic()
    for j in pending:
        stop();key=j['choice_key'];path=OUT/'native_choices'/(key+'.json');d=forward(j)
        record=dict(choice_key=key,question_ordered_sha256=qhash,native_temperature=T0,
            revision='9ff7cf9838e59df461c276b7699d56b244d2af58',reused=False,FLA_only=True,
            choice_provider_identity=backend,inference_batch_size=1,**d)
        record['record_sha256']=digest(record);validate(record,key,qhash);assert not path.exists();atomic(path,record);done+=1
        if done%10==0 or done==55020:
            elapsed=time.monotonic()-start;mean=elapsed/(done-initial)
            atomic(OUT/'choice_status.json',dict(stage='FLA_Choice_GPU0',complete=False,completed=done,expected=55020,
                remaining=55020-done,new_calls_this_process=done-initial,elapsed_seconds=elapsed,
                recent_mean_forward_seconds=mean,estimated_remaining_choice_seconds=mean*(55020-done),
                physical_gpu=0,batch_size=1,streams=1,FLA_only=True,dispatch_calls=adapter.calls,updated_unix=time.time()))
            print('FLA_FULL20_CHOICE',done,'/55020',mean,flush=True)
    files={};reused=0
    for j in jobs:
        path=OUT/'native_choices'/(j['choice_key']+'.json');c=read(path);validate(c,j['choice_key'],qhash)
        files[path.name]=file_sha(path);reused+=c['reused']
    assert len(files)==55020 and reused==1200
    atomic(OUT/'native_manifest.json',dict(files=files))
    atomic(OUT/'choice_audit.json',dict(passed=True,unique_choices=55020,native_reused=1200,native_new=53820,
        all_results_FLA_only=True,reference_backend_reused=0,backend_identity=backend,physical_gpu=0,
        native_manifest_sha256=file_sha(OUT/'native_manifest.json')))
    atomic(OUT/'choice_status.json',dict(stage='complete',complete=True,completed=55020,expected=55020,
        remaining=0,FLA_only=True,physical_gpu=0,updated_unix=time.time()))


def route_one_fla(key):
    validate(read(OUT/'native_choices'/(key+'.json')),key,ordered_digest(read(OUT/'question.json')))
    return frozen.route_one(key)


def routing():
    verify();bind()
    jobs=rows(OUT/'unique_choice_inputs.jsonl');pending={j['choice_key'] for j in jobs}
    (OUT/'selection_cache').mkdir(exist_ok=True)
    for path in (OUT/'selection_cache').glob('*.json'):
        assert read(path)['protocol_sha256']==file_sha(OUT/'protocol.json');pending.discard(path.stem)
    begun=time.time()
    # Linux fork inherits the process-local OUT/protocol bindings of the unchanged scientific route function.
    import multiprocessing
    with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:
        while pending:
            stop();ready=[j['choice_key'] for j in jobs if j['choice_key'] in pending and
                (OUT/'native_choices'/(j['choice_key']+'.json')).exists()][:64]
            if ready:
                for key in pool.map(route_one_fla,ready,chunksize=1):pending.remove(key)
            else:time.sleep(10)
            atomic(OUT/'routing_status.json',dict(complete=False,completed_unique=55020-len(pending),
                expected_unique=55020,elapsed_seconds=time.time()-begun,updated_unix=time.time()))
    mixes={};files={};memo={};reuse=read(OUT/'reused_choices.json');matches=0;errors=[]
    import numpy as np
    for r in rows(OUT/'requests.jsonl'):
        key=text_key(r['request'])
        if key not in memo:
            path=OUT/'selection_cache'/(key+'.json');d=read(path)
            assert d['native_choice_sha256']==file_sha(OUT/'native_choices'/(key+'.json'))
            memo[key]=d['mixture'];files[str(path.relative_to(OUT))]=file_sha(path);errors.append(d['independent_weight_max_error'])
            if key in reuse:
                decision=QUALITY/'decisions'/(reuse[key]['old_request_id']+'.json')
                assert file_sha(decision)==read(QUALITY/'routing_manifest.json')['files'][str(decision.relative_to(QUALITY))]
                old=read(decision)['mixture'];got=memo[key]
                assert old['indices']==got['indices'] and np.array_equal(np.asarray(old['weights'],dtype=np.float32),np.asarray(got['weights'],dtype=np.float32))
                matches+=1
        mixes[r['request_id']]=memo[key]
    assert len(mixes)==55046 and matches==1200
    atomic(OUT/'mixtures.json',mixes);atomic(OUT/'routing_manifest.json',dict(files=files))
    atomic(OUT/'routing_audit.json',dict(passed=True,unique_choices=55020,requests=55046,
        validated_FLA1200_sets_and_actual_FP32_coefficients_equal=matches,independent_kernel_weight_max_error=max(errors),
        mixtures_sha256=file_sha(OUT/'mixtures.json'),k_mean=statistics.mean(m['k'] for m in mixes.values()),k_max=max(m['k'] for m in mixes.values())))
    atomic(OUT/'routing_status.json',dict(complete=True,completed_unique=55020,requests=55046))


def generation():
    bind();import flash12_t175_full20_generation as wrapper
    wrapper.OUT=OUT;wrapper.METHOD=METHOD;wrapper.verify=verify;wrapper.bound_engine=frozen.bound_engine
    wrapper.main()


def analyze():
    bind();frozen.analyze()
    report=OUT/'report.md';report.write_text(report.read_text().replace('# Flash v1.2 T=1.75：','# Flash v1.2 T=1.75 + FLA-only：',1)+
        '\n本版本所有Choice统一使用FLA-only 0.5.2，独立缓存；原生参考结果未混入。生成沿用原冻结镜像与完整全量RNG。\n')


def seal():bind();frozen.seal()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','native','routing','generation','analyze','seal'])
    globals()[ap.parse_args().stage]()
