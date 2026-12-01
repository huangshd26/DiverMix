"""Frozen Parameter-DPP experiment: exact kernel, cached choices, paired pilot."""
import argparse
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
from parameter_dpp import greedy_map, exact_map

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/parameter_dpp_v1'
SOURCE = ROOT / 'reports/jev_choice_mixture1200'
CHOICE = ROOT / 'reports/jev_choice_replaced20_v2_openrouter1200'
METHODS = ['base', 'choice_top1', 'choice_top3', 'choice_all_equal',
           'choice_all_weighted', 'diagonal_equal', 'dpp_equal', 'choice_matched_k']
CODE = ['scripts/parameter_dpp.py', 'scripts/run_parameter_dpp_v1.py',
        'scripts/continue_parameter_dpp_v1.py', 'tests/test_parameter_dpp.py',
        'scripts/logo193_bf16_runtime.py', 'scripts/logo_bf16_runtime.py',
        'scripts/test_jev_semantic_gpu.py', 'scripts/jev_replaced20_scoring.py',
        'scripts/logo193_scoring.py', 'vendor/LoGo/utils/model.py']


def read(p): return json.loads(Path(p).read_text())
def digest(b): return hashlib.sha256(b).hexdigest()
def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()
def encoded(v): return json.dumps(v, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
def save(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name+'.tmp')
    with temp.open('w') as f:
        json.dump(v, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    temp.replace(p)
def rows(p):
    with Path(p).open() as f: return [json.loads(line) for line in f if line.strip()]
def csvsave(p, values):
    values=list(values)
    with Path(p).open('w') as f:
        writer=csv.DictWriter(f, fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
def stop():
    if (OUT/'stop_requested.json').exists(): raise RuntimeError('Experiment stop requested')
def status(stage, **kw): save(OUT/'status.json', dict(stage=stage, updated_unix=time.time(), **kw))
def verify():
    stop(); p=read(OUT/'protocol.json')
    for name,h in p['source_sha256'].items():
        if sha(ROOT/name)!=h: raise ValueError('Frozen source changed: '+name)
    for name,h in p['files'].items():
        if sha(OUT/name)!=h: raise ValueError('Frozen input changed: '+name)
    return p


def prepare():
    if (OUT/'protocol.json').exists(): verify(); print('Already prepared');return
    OUT.mkdir(parents=True,exist_ok=True)
    assert read(CHOICE/'independent_audit.json')['passed']
    assert read(SOURCE/'completion_audit.json')['passed']
    assert (SOURCE/'requests.json').read_bytes()==(CHOICE/'requests.json').read_bytes()
    source=read(SOURCE/'protocol.json')
    poolpath=ROOT/'reports/logo193_12family_bbh8/pool.json'
    experts=read(poolpath)['experts']; registry=[]
    for e in experts:
        folder=ROOT/'models/LoGo-loras-collection/Llama-3.1-8B-loras-flanv2'/e['asset_id']
        c=read(folder/'adapter_config.json')
        assert c['r']==c['lora_alpha']==16 and set(c['target_modules'])=={'q_proj','v_proj'}
        assert not any(c.get(k) for k in ['fan_in_fan_out','use_dora','use_rslora','rank_pattern','alpha_pattern'])
        assert sha(folder/'adapter_config.json')==e['config_sha256']
        registry.append(dict(e, path=str(folder.relative_to(ROOT)), rank=16, scaling=1.0))
    assert len(registry)==193 and len({e['expert_id'] for e in registry})==193
    requests=read(SOURCE/'requests.json'); request_by_id={r['request_id']:r for r in requests}
    mapping=read(SOURCE/'mapping.json'); choices={}; hashes={}
    for req in requests:
        f=CHOICE/'requests'/req['request_id']/'choice.json'; d=read(f); probabilities=d['probabilities']
        # Existing Choice uses a canonical JSON-string hash, not raw UTF-8.
        assert d['request_sha256']==digest(json.dumps(req['request'],ensure_ascii=False,separators=(',',':')).encode())
        assert set(probabilities)=={e['expert_id'] for e in experts}
        assert all(math.isfinite(v) and v>=0 for v in probabilities.values())
        assert math.isclose(sum(probabilities.values()),1,abs_tol=1e-10)
        choices[req['request_id']]=probabilities;hashes[str(f.relative_to(ROOT))]=sha(f)
    partitions={}; offline={}; selected=[]; dev=[]; reserve=[]
    for task in source['datasets']:
        ids=mapping[task]
        assert len(ids)==50
        order=sorted(ids,key=lambda rid:digest(('parameter-dpp-v1-split:'+rid).encode()))
        partitions[task]=dict(development=order[:10],holdout=order[10:15],reserve=order[15:])
        dev.extend(order[:10]); selected.extend(order[10:15]);reserve.extend(order[15:])
        raw=rows(SOURCE/'inputs'/Path(*task.split('.',1))/'test.jsonl')
        for i,rid in enumerate(ids):
            assert raw[i]['context']==request_by_id[rid]['request']
            if rid in selected:
                offline[rid]=dict(task=task,family=source['families'][task],completion=raw[i]['completion'])
    assert len(selected)==120 and len(dev)==240 and len(reserve)==840
    assert not (set(selected)&set(dev) or set(selected)&set(reserve))
    save(OUT/'adapter_registry.json',registry)
    save(OUT/'choices.json',choices)
    save(OUT/'requests.json',requests)
    save(OUT/'partitions.json',partitions)
    save(OUT/'holdout_requests.json',[request_by_id[r] for r in selected])
    save(OUT/'offline_reference.json',offline)
    names=['adapter_registry.json','choices.json','requests.json','partitions.json',
           'holdout_requests.json','offline_reference.json']
    inputs={str(poolpath.relative_to(ROOT)):sha(poolpath),
            str((SOURCE/'protocol.json').relative_to(ROOT)):sha(SOURCE/'protocol.json'),
            str((CHOICE/'choice_fixed_version.json').relative_to(ROOT)):sha(CHOICE/'choice_fixed_version.json')}
    inputs.update(hashes)
    p=dict(version='parameter-dpp-v1',frozen_at_unix=time.time(),rho=4.,eta=1.,tol=1e-10,
           kernel='Exact normalized Frobenius Gram of native scaled BA; all32 layers q/v; module weight1',
           kernel_arithmetic='FP32 CUDA matmul, TF32 disabled; FP64 accumulation and normalization; CPU FP64 anchor audit',
           sketch='No sketch in primary V1; fixed isotropic Gaussian sketch validation at8/16/32, seeds0/1/2',
           fusion='Native sum_i w_i B_i A_i; fusion=False rank concatenation; equal1/k except named weighted baseline',
           methods=METHODS,development_requests=240,holdout_requests=120,reserve_requests=840,
           split_seed='parameter-dpp-v1-split',hyperparameter_policy='rho4 eta1 fixed a priori from plan reference; no quality tuning',
           generation=dict(input_max_tokens=2048,max_new_tokens=256,do_sample=True,temperature=.6,top_p=.9,top_k=50,eos_token_id=128001),
           rng='Per-request SHA256(parameter-dpp-v1-rng:ID) first8 hex; same seed and sorted branch order across methods; own fresh outputs',
           aggregation='Equal20 family macro EM; subunits equal within family; paired within-task bootstrap5000 seed0',
           primary_comparison='dpp_equal minus choice_matched_k; also diagonal_equal and existing-rule choice_all_weighted',
           independence='Prospectively frozen DPP holdout within previously evaluated1200 historical requests. Not a new benchmark or unseen-to-all-methods set.',
           stage_gates=dict(kernel_min_eigenvalue=-1e-6,anchor_relative_error_max=1e-4,
                            minimum_changed_selections_vs_diagonal=1),
           inference_image=source['inference_image'],api_calls=0,extra_online_base_forwards=0,
           source_sha256={**inputs,**{n:sha(ROOT/n) for n in CODE}},files={n:sha(OUT/n) for n in names},
           physical_gpu_kernel=0,physical_gpu_generation=1,quality_scope='First-round pilot; no stable quality claim from120 requests')
    for name in CODE:
        dest=OUT/'code_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
    save(OUT/'protocol.json',p)
    status('prepared',holdout_requests=120,development_requests=240)
    print('FROZEN: rho4 eta1; exact kernel; 240dev/120pilot/840reserve; 0 newAPI',flush=True)


def normalize(G):
    norms=np.sqrt(np.diag(G))
    if np.any(norms<=0) or not np.isfinite(norms).all():raise ValueError('Invalid delta norm')
    K=G/norms[:,None]/norms[None,:]
    return (K+K.T)/2,norms


def kernel():
    p=verify()
    if (OUT/'kernel_validation.json').exists():
        v=read(OUT/'kernel_validation.json'); assert v['passed'] and sha(OUT/'parameter_kernel.npy')==v['kernel_sha256'];return
    import torch
    from safetensors import safe_open
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    registry=read(OUT/'adapter_registry.json'); n=len(registry)
    handles=[]
    for e in registry:
        f=ROOT/e['path']/'adapter_model.safetensors'
        assert sha(f)==e['asset_sha256'],e['expert_id']
        handles.append(safe_open(f,framework='numpy'))
    keys=sorted(k for k in handles[0].keys() if '.lora_A.' in k)
    assert len(keys)==64 and all(set(h.keys())==set(handles[0].keys()) for h in handles)
    G=np.zeros((n,n),np.float64)
    # Label-free anchors: ten most frequent supported IDs plus first two registry IDs.
    frequency=collections.Counter(e for probs in read(OUT/'choices.json').values() for e,v in probs.items() if v>0)
    idmap={e['expert_id']:i for i,e in enumerate(registry)}
    anchors=sorted({0,1}|{idmap[e] for e,_ in frequency.most_common(10)})
    exact_anchor=np.zeros((len(anchors),len(anchors)),np.float64)
    sketches={(dim,seed):[] for dim in [8,16,32] for seed in [0,1,2]}
    started=time.time()
    for module,ka in enumerate(keys):
        stop();kb=ka.replace('.lora_A.','.lora_B.')
        A=np.stack([h.get_tensor(ka) for h in handles]); B=np.stack([h.get_tensor(kb).T for h in handles])
        assert A.dtype==B.dtype==np.float32 and A.shape[1]==B.shape[1]==16
        a=torch.from_numpy(A).cuda();b=torch.from_numpy(B).cuda()
        aa=(a.flatten(0,1)@a.flatten(0,1).T).reshape(n,16,n,16).permute(0,2,1,3)
        bb=(b.flatten(0,1)@b.flatten(0,1).T).reshape(n,16,n,16).permute(0,2,1,3)
        G+=(aa.double()*bb.double()).sum((2,3)).cpu().numpy()
        ad=A[anchors].astype(np.float64);bd=B[anchors].astype(np.float64);na=len(anchors)
        ae=(ad.reshape(na*16,-1)@ad.reshape(na*16,-1).T).reshape(na,16,na,16).transpose(0,2,1,3)
        be=(bd.reshape(na*16,-1)@bd.reshape(na*16,-1).T).reshape(na,16,na,16).transpose(0,2,1,3)
        exact_anchor+=np.sum(ae*be,axis=(2,3))
        for (dim,seed),blocks in sketches.items():
            rng=np.random.default_rng(np.random.SeedSequence([seed,module,20261104]))
            # E[P P^T]=I and E[R R^T]=I, including different q/v dimensions.
            P=torch.from_numpy((rng.standard_normal((B.shape[-1],dim))/math.sqrt(dim)).astype(np.float32)).cuda()
            R=torch.from_numpy((rng.standard_normal((A.shape[-1],dim))/math.sqrt(dim)).astype(np.float32)).cuda()
            z=(b@P).transpose(1,2)@(a@R)
            blocks.append(z.cpu().numpy().reshape(n,-1))
        del a,b,aa,bb,ad,bd,ae,be
        status('kernel',modules_completed=module+1,modules_total=len(keys),seconds=time.time()-started)
        print('KERNEL',module+1,'/64',round(time.time()-started,1),'s',flush=True)
    K,norms=normalize(G);anchorK,_=normalize(exact_anchor)
    relative=float(np.max(abs(G[np.ix_(anchors,anchors)]-exact_anchor)/np.maximum(abs(exact_anchor),1e-20)))
    np.save(OUT/'parameter_gram.npy',G);np.save(OUT/'parameter_kernel.npy',K);np.save(OUT/'parameter_norms.npy',norms)
    sketch_info=[]
    for (dim,seed),blocks in sketches.items():
        z=np.concatenate(blocks,axis=1).astype(np.float64);phi=z/np.linalg.norm(z,axis=1)[:,None]
        ks=phi@phi.T
        name=f'sketch_kernel_d{dim}_s{seed}.npy';np.save(OUT/name,ks)
        err=abs(ks-K);np.fill_diagonal(err,0)
        sketch_info.append(dict(dim=dim,seed=seed,file=name,sha256=sha(OUT/name),
                                mean_absolute_error=float(err[np.triu_indices(n,1)].mean()),max_absolute_error=float(err.max())))
    eig=np.linalg.eigvalsh(K);off=K[np.triu_indices(n,1)]
    pairs=sorted(((float(K[i,j]),registry[i]['expert_id'],registry[j]['expert_id']) for i in range(n) for j in range(i)),reverse=True)[:30]
    validation=dict(passed=bool(eig[0]>=p['stage_gates']['kernel_min_eigenvalue'] and relative<1e-4),
                    kernel_sha256=sha(OUT/'parameter_kernel.npy'),gram_sha256=sha(OUT/'parameter_gram.npy'),
                    norms_sha256=sha(OUT/'parameter_norms.npy'),protocol_sha256=sha(OUT/'protocol.json'),
                    modules=64,experts=n,minimum_eigenvalue=float(eig[0]),maximum_eigenvalue=float(eig[-1]),
                    symmetry_max_error=float(abs(K-K.T).max()),diagonal_max_error=float(abs(np.diag(K)-1).max()),
                    anchor_indices=anchors,anchor_gram_relative_error_max=relative,
                    anchor_kernel_error_max=float(abs(K[np.ix_(anchors,anchors)]-anchorK).max()),
                    offdiagonal=dict(min=float(off.min()),median=float(np.median(off)),max=float(off.max())),
                    norm_ratio_max_min=float(norms.max()/norms.min()),top_similar_pairs=pairs,sketches=sketch_info,
                    seconds=time.time()-started,extra_online_base_forwards=0,api_calls=0)
    save(OUT/'kernel_validation.json',validation)
    assert validation['passed'],validation
    print('KERNEL PASSED',json.dumps({k:v for k,v in validation.items() if k not in ['top_similar_pairs','sketches']}),flush=True)


def select_one(probs,K,registry,p):
    candidates=sorted((i for i,e in enumerate(registry) if probs[e['expert_id']]>0),key=lambda i:registry[i]['expert_id'])
    probabilities=np.array([probs[registry[i]['expert_id']] for i in candidates])
    result=greedy_map(probabilities,K[np.ix_(candidates,candidates)],p['rho'],p['eta'],p['tol'])
    diagonal=greedy_map(probabilities,np.eye(len(candidates)),p['rho'],p['eta'],p['tol'])
    chosen=[candidates[i] for i in result['selected']]
    ranked=sorted(candidates,key=lambda i:(-probs[registry[i]['expert_id']],registry[i]['expert_id']))
    return dict(candidates=candidates,ranked=ranked,selected=chosen,k=len(chosen),trace=result['trace'],logdet=result['logdet'],
                diagonal=[candidates[i] for i in diagonal['selected']],matched=ranked[:len(chosen)])


def selection():
    p=verify();validation=read(OUT/'kernel_validation.json');assert validation['passed']
    assert sha(OUT/'parameter_kernel.npy')==validation['kernel_sha256']
    K=np.load(OUT/'parameter_kernel.npy');registry=read(OUT/'adapter_registry.json');choices=read(OUT/'choices.json')
    partitions=read(OUT/'partitions.json');dev={r for t in partitions.values() for r in t['development']}
    selected={}; diagnostics=[];started=time.perf_counter()
    for rid,probs in choices.items():
        result=select_one(probs,K,registry,p);selected[rid]=result
        diagnostics.append(dict(request_id=rid,candidates=len(result['candidates']),k=result['k'],
                                diagonal_k=len(result['diagonal']),changed_vs_diagonal=set(result['selected'])!=set(result['diagonal']),
                                changed_vs_matched=set(result['selected'])!=set(result['matched']),logdet=result['logdet']))
    elapsed=time.perf_counter()-started
    save(OUT/'selections.json',selected);csvsave(OUT/'selection_diagnostics.csv',diagnostics)
    # Exact-objective checks use development only, fixed first eight <=12-candidate instances.
    oracle=[]
    for rid in sorted(dev):
        s=selected[rid];c=s['candidates']
        if len(c)>12:continue
        probs=[choices[rid][registry[i]['expert_id']] for i in c]
        optimum=exact_map(probs,K[np.ix_(c,c)],p['rho'],p['eta'])
        oracle.append(dict(request_id=rid,n=len(c),greedy_logdet=s['logdet'],exact_logdet=optimum['logdet'],
                           gap=max(0,optimum['logdet']-s['logdet'])))
        if len(oracle)==8:break
    # Sketch selection stability uses all cached inputs, no references or generations.
    stability=[]
    for entry in validation['sketches']:
        assert sha(OUT/entry['file'])==entry['sha256'];ks=np.load(OUT/entry['file']);same=0;kdiff=[]
        for rid,probs in choices.items():
            c=selected[rid]['candidates'];ps=[probs[registry[i]['expert_id']] for i in c]
            r=greedy_map(ps,ks[np.ix_(c,c)],p['rho'],p['eta'],p['tol'])
            same+=set(c[i] for i in r['selected'])==set(selected[rid]['selected'])
            kdiff.append(abs(r['k']-selected[rid]['k']))
        stability.append(dict(dim=entry['dim'],seed=entry['seed'],exact_set_agreement=same/len(choices),mean_absolute_k_difference=float(np.mean(kdiff))))
    changed=sum(d['changed_vs_diagonal'] for d in diagnostics)
    summary=dict(passed=changed>=p['stage_gates']['minimum_changed_selections_vs_diagonal'],requests=len(choices),
                 k_histogram=dict(collections.Counter(d['k'] for d in diagnostics)),
                 k_mean=float(np.mean([d['k'] for d in diagnostics])),
                 changed_vs_diagonal=changed,changed_vs_matched=sum(d['changed_vs_matched'] for d in diagnostics),
                 milliseconds_per_request=1000*elapsed/len(choices),exact_objective_audits=oracle,sketch_stability=stability,
                 selections_sha256=sha(OUT/'selections.json'),kernel_sha256=sha(OUT/'parameter_kernel.npy'),
                 quality_evaluated=False,api_calls=0,extra_online_base_forwards=0)
    save(OUT/'selection_validation.json',summary)
    # Freeze every generation job before any model output is produced.
    jobmap={};jobs={}
    for req in read(OUT/'holdout_requests.json'):
        rid=req['request_id'];s=selected[rid];probs=choices[rid]
        variants=dict(base=[],choice_top1=s['ranked'][:1],choice_top3=s['ranked'][:3],
                      choice_all_equal=s['candidates'],choice_all_weighted=s['candidates'],
                      diagonal_equal=s['diagonal'],dpp_equal=s['selected'],choice_matched_k=s['matched'])
        jobmap[rid]={}
        for method,indices in variants.items():
            indices=sorted(indices);weights=[1/len(indices)]*len(indices) if indices else []
            if method=='choice_all_weighted':weights=[probs[registry[i]['expert_id']] for i in indices]
            seed=int(digest(('parameter-dpp-v1-rng:'+rid).encode())[:8],16)
            job=dict(request_id=rid,request_sha256=digest(req['request'].encode()),indices=indices,weights=weights,seed=seed)
            jid=digest(encoded(job))[:24];jobmap[rid][method]=jid
            if jid in jobs:assert jobs[jid]==job
            jobs[jid]=job
    save(OUT/'generation_jobs.json',jobs);save(OUT/'method_jobs.json',jobmap)
    freeze=dict(protocol_sha256=sha(OUT/'protocol.json'),kernel_sha256=sha(OUT/'parameter_kernel.npy'),
                selections_sha256=sha(OUT/'selections.json'),jobs_sha256=sha(OUT/'generation_jobs.json'),
                method_jobs_sha256=sha(OUT/'method_jobs.json'),unique_generations=len(jobs),logical_generations=120*len(METHODS),
                note='Identical request/indices/weights/RNG share one generation; not independent repetitions')
    save(OUT/'generation_freeze.json',freeze)
    status('selection_complete',kernel_gate=True,selection_gate=summary['passed'],unique_generations=len(jobs))
    report=['# Parameter DPP V1：前两阶段结果','',
            '冻结 rho=4、eta=1；原始Choice不修改；主核为全部193专家、64模块的精确归一化Frobenius Gram。',
            f"核最小特征值：{validation['minimum_eigenvalue']:.6g}；FP64锚点Gram最大相对误差：{validation['anchor_gram_relative_error_max']:.3g}。",
            f"1200条中，DPP相对Diagonal-only改变{changed}条，相对同k Choice Top-k改变{summary['changed_vs_matched']}条。",
            f"k均值{summary['k_mean']:.3f}；分布{summary['k_histogram']}。选择平均耗时{summary['milliseconds_per_request']:.3f}ms（含核校验）。",
            '',f"预先冻结120条首轮DPP留出、{len(jobs)}个唯一生成（960逻辑方法输出）；240开发、840保留。",
            '本留出来自已使用过的历史1200请求，只独立于本轮DPP开发，不是全方法从未见过的新测试集。',
            '生成质量尚未验证；结构与选择变化不代表质量提升。',
            '原始Choice缓存、已有实验源码与权重保持不变。']
    (OUT/'stage12_report.md').write_text('\n\n'.join(report)+'\n')
    print('SELECTION',json.dumps({k:v for k,v in summary.items() if k not in ['sketch_stability','exact_objective_audits']}),flush=True)


def check_freeze():
    p=verify();f=read(OUT/'generation_freeze.json')
    for name,key in [('protocol.json','protocol_sha256'),('parameter_kernel.npy','kernel_sha256'),
                     ('selections.json','selections_sha256'),('generation_jobs.json','jobs_sha256'),('method_jobs.json','method_jobs_sha256')]:
        assert sha(OUT/name)==f[key],name
    assert read(OUT/'kernel_validation.json')['passed'] and read(OUT/'selection_validation.json')['passed']
    return p,f


def generate():
    p,freeze=check_freeze()
    import random
    import torch
    from logo193_bf16_runtime import Runtime193
    from test_jev_semantic_gpu import check_packing
    runtime=Runtime193();runtime.hook.remove();runtime.hidden=None
    assert runtime.model.generation_config.eos_token_id==128001
    requests={r['request_id']:r['request'] for r in read(OUT/'holdout_requests.json')}
    jobs=read(OUT/'generation_jobs.json')
    extremes=max(jobs.values(),key=lambda j:len(j['indices']))
    check=check_packing(runtime,extremes['indices'],extremes['weights'])
    runtime.activate([]);runtime.check_activation([],[])
    save(OUT/'gpu_preflight.json',dict(passed=True,packing=check,base_isolation=True,freeze_sha256=sha(OUT/'generation_freeze.json')))
    for position,(jid,job) in enumerate(jobs.items()):
        stop();f=OUT/'generations'/(jid+'.json')
        if f.exists():
            d=read(f);assert d['job']==job and d['freeze_sha256']==sha(OUT/'generation_freeze.json');continue
        runtime.activate(job['indices'],job['weights'],fusion=False);runtime.check_activation(job['indices'],job['weights'])
        ids=runtime.ids(requests[job['request_id']]);runtime.tokenizer.padding_side='left'
        def infer():
            random.seed(job['seed']);np.random.seed(job['seed']);torch.manual_seed(job['seed']);torch.cuda.manual_seed_all(job['seed'])
            with torch.inference_mode():
                output=runtime.model.generate(input_ids=ids,max_new_tokens=256,do_sample=True,temperature=.6,top_p=.9,top_k=50,
                                              pad_token_id=runtime.tokenizer.pad_token_id,stopping_criteria=None)
            torch.cuda.synchronize()
            return output[0,ids.shape[1]:].cpu().tolist()
        begun=time.monotonic();tokens=infer()
        # First actual request replay checks deterministic request RNG and restoration.
        if position==0:
            runtime.activate([]);runtime.activate(job['indices'],job['weights'],fusion=False)
            assert tokens==infer(),'Same-request replay mismatch'
        text=runtime.tokenizer.decode(tokens,skip_special_tokens=True).strip()
        save(f,dict(job=job,job_id=jid,freeze_sha256=sha(OUT/'generation_freeze.json'),
                    tokens=tokens,decoded=text,input_tokens=int(ids.shape[1]),input_ids_sha256=digest(ids.cpu().numpy().tobytes()),
                    seconds=time.monotonic()-begun))
        status('generating',completed=position+1,total=len(jobs),logical_outputs=freeze['logical_generations'])
        if (position+1)%10==0:print('GENERATED',position+1,'/',len(jobs),flush=True)
    # Reload tokenizer outputs for every job, rather than trusting stored decoded text.
    for jid in jobs:
        d=read(OUT/'generations'/(jid+'.json'))
        assert runtime.tokenizer.decode(d['tokens'],skip_special_tokens=True).strip()==d['decoded']
    save(OUT/'generation_complete.json',dict(passed=True,jobs=len(jobs),logical_outputs=freeze['logical_generations'],
                                           freeze_sha256=sha(OUT/'generation_freeze.json'),token_redecode_passed=True))
    status('generation_complete',completed=len(jobs),total=len(jobs))


def analyze():
    p,freeze=check_freeze();done=read(OUT/'generation_complete.json');assert done['passed']
    from jev_replaced20_scoring import score
    jobs=read(OUT/'generation_jobs.json');mapping=read(OUT/'method_jobs.json');refs=read(OUT/'offline_reference.json')
    values=[];hashes={};input_hashes={}
    for jid,job in jobs.items():
        f=OUT/'generations'/(jid+'.json');d=read(f)
        assert d['job']==job and d['job_id']==jid and d['freeze_sha256']==sha(OUT/'generation_freeze.json')
        assert len(d['tokens'])<=256 and d['input_tokens']<=2048
        rid=job['request_id'];input_hashes.setdefault(rid,d['input_ids_sha256']);assert input_hashes[rid]==d['input_ids_sha256']
        hashes[jid]=sha(f)
    for rid,methods in mapping.items():
        for method,jid in methods.items():
            d=read(OUT/'generations'/(jid+'.json'));ref=refs[rid]
            scores=score(d['decoded'],ref['completion'],ref['task'])
            values.append(dict(request_id=rid,method=method,task=ref['task'],family=ref['family'],
                               primary=float(scores['primary']),all_alias=float(scores['all_alias_sensitivity']),
                               k=len(d['job']['indices']),job_id=jid,seconds=d['seconds']))
    csvsave(OUT/'request_scores.csv',values)
    bytask={};byrequest={}
    for v in values:
        bytask.setdefault((v['method'],v['task']),[]).append(v['primary'])
        byrequest.setdefault(v['request_id'],{})[v['method']]=v['primary']
    tasks=list(read(OUT/'partitions.json'));family={r['task']:r['family'] for r in refs.values()}
    def macro(method,sample=None):
        taskmeans={t:float(np.mean(bytask[(method,t)] if sample is None else sample[t])) for t in tasks}
        families=collections.defaultdict(list)
        for t,v in taskmeans.items():families[family[t]].append(v)
        return float(np.mean([np.mean(v) for v in families.values()]))
    totals={m:dict(macro=macro(m),mean_k=float(np.mean([v['k'] for v in values if v['method']==m]))) for m in METHODS}
    rng=np.random.default_rng(0);taskids={t:[r for r,ref in refs.items() if ref['task']==t] for t in tasks}
    comparisons=[]
    for reference in [m for m in METHODS if m!='dpp_equal']:
        diffs={t:np.array([byrequest[r]['dpp_equal']-byrequest[r][reference] for r in taskids[t]]) for t in tasks}
        bs=[]
        draws={t:rng.integers(0,len(v),(5000,len(v))) for t,v in diffs.items()}
        grouped=collections.defaultdict(list)
        for t,v in diffs.items():grouped[family[t]].append(v[draws[t]].mean(1))
        bs=np.mean([np.mean(v,axis=0) for v in grouped.values()],axis=0)
        wins=sum(v['dpp_equal']>v[reference] for v in byrequest.values());losses=sum(v['dpp_equal']<v[reference] for v in byrequest.values())
        comparisons.append(dict(reference=reference,delta=totals['dpp_equal']['macro']-totals[reference]['macro'],
                                ci95=np.quantile(bs,[.025,.975]).tolist(),
                                ci98_333=np.quantile(bs,[1/120,1-1/120]).tolist(),
                                wins=wins,losses=losses,ties=len(refs)-wins-losses,harm_micro=losses/len(refs)))
    summary=dict(complete=True,audit_passed=True,scope=p['quality_scope'],independence=p['independence'],
                 requests=len(refs),unique_generations=len(jobs),logical_outputs=len(values),
                 totals=totals,comparisons=comparisons,hyperparameters=dict(rho=p['rho'],eta=p['eta']),
                 api_calls=0,extra_online_base_forwards=0,development_quality_tuning=False,
                 generation_hashes=hashes,protocol_sha256=sha(OUT/'protocol.json'))
    save(OUT/'summary.json',summary)
    report=['# Parameter DPP V1：冻结首轮评测','',p['independence'],'',
            '首轮120请求，24单元各5条；240开发请求未用于质量调参，840请求保留。固定rho4、eta1；全部原生sumBA融合。',
            '同一请求各方法使用同种子与排序后的分支；相同请求/权重/子集共用生成，不当独立重复。',
            '', '|方法|20家族宏EM|平均k|','|---|---:|---:|']
    for m,v in totals.items():report.append(f"|{m}|{100*v['macro']:.2f}|{v['mean_k']:.2f}|")
    report+=['','|DPP相对方法|差值pp|95%区间pp|胜/平/负|','|---|---:|---|---|']
    for c in comparisons:report.append(f"|{c['reference']}|{100*c['delta']:+.2f}|[{100*c['ci95'][0]:+.2f}, {100*c['ci95'][1]:+.2f}]|{c['wins']}/{c['ties']}/{c['losses']}|")
    report+=['','区间为任务内配对bootstrap5000；三项预设关键比较另存Bonferroni98.333%区间。单seed、小样本pilot，不能据此保证跨请求稳定收益。',
             '该留出只独立于本轮DPP开发；历史基准与任务曾用于其他实验。',
             'Kernel结构、选集变化与质量必须分别判断；若同k Top-k持平，仅说明改变成员无已证收益，不能单凭此否定核决定k的作用。']
    (OUT/'report.md').write_text('\n'.join(report)+'\n')
    save(OUT/'completion_audit.json',dict(passed=True,requests=len(refs),unique_generations=len(jobs),logical_outputs=len(values),
                                          input_hashes_consistent=True,weights_ids_rng_frozen=True,source_hashes_unchanged=True,
                                          token_redecode_passed=done['token_redecode_passed'],protocol_sha256=sha(OUT/'protocol.json')))
    status('complete',requests=len(refs),unique_generations=len(jobs))
    print('COMPLETE',json.dumps(totals),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','kernel','selection','generate','analyze']);args=ap.parse_args()
    globals()[args.stage]()


if __name__=='__main__':main()
