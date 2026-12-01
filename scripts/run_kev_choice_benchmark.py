"""Kev replacement experiment; frozen historical inputs, algorithms and controls."""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import time

from kev_local_backend import atomic, digest, file_sha, identity_fingerprint

ROOT = Path(__file__).resolve().parents[1]
METHOD = 'kev_choice_dpp_kernel075'
JEV1200 = 'jev_choice_dpp_kernel_tw075_crn'
JEVFULL = 'jev_frozen_choice_dpp_kernel075'
CONTROLS = ['base', 'loraretriever', 'logo_norm', 'logo_entropy', 'jev']
LABELS = dict(base='Base', loraretriever='LoRARetriever', logo_norm='LoGo Norm',
              logo_entropy='LoGo Entropy', jev='Official Jev + DPP + Kernel .75',
              kev='Local Kev-4B + DPP + Kernel .75')
ROOTS = dict(sample1200='reports/kev_choice_dpp1200_v1', full20='reports/kev_choice_dpp_full20_v1')
NEW_CODE = ['scripts/run_kev_choice_benchmark.py', 'scripts/continue_kev_choice_benchmark.py',
            'scripts/audit_kev_choice_benchmark.py', 'tests/test_kev_choice_benchmark.py']
DEPENDENCIES = ['scripts/kev_local_backend.py', 'scripts/kev_choice_router.py',
    'configs/kev_local_choice_v1.json', 'configs/kev_choice_dpp_kernel_tw075_v1.json',
    'scripts/parameter_dpp.py', 'scripts/parameter_dpp_refinement.py',
    'scripts/parameter_dpp_quality_floor.py', 'scripts/choice_kernel_weights.py',
    'scripts/kernel_weight_temperature.py', 'scripts/jev_specific_choice.py',
    'scripts/jev_semantic_router.py', 'scripts/jev_readme_cards.py',
    'scripts/logo193_bf16_runtime.py', 'scripts/logo_bf16_runtime.py',
    'scripts/run_logo_baselines_v2.py', 'scripts/choice_dpp_reference_rng.py',
    'scripts/jev_replaced20_scoring.py', 'scripts/logo193_scoring.py',
    'scripts/logo_author_eval_protocol.py', 'scripts/test_jev_semantic_gpu.py']
DEPENDENCIES += ['scripts/run_kev_local_integration.py', 'scripts/run_kev_local_e2e.py']


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def outdir(scope):
    return ROOT/ROOTS[scope]


def text_key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def stop(out):
    if (out/'stop_requested.json').exists():
        raise RuntimeError('Kev experiment stop requested')


def verify(out, protected=False):
    stop(out)
    p = read(out/'protocol.json')
    for n, h in p['source_sha256'].items():
        assert file_sha(ROOT/n) == h, 'Changed source: '+n
    for n, h in p['files'].items():
        assert file_sha(out/n) == h, 'Changed experiment input: '+n
    for t, h in p['data_sha256'].items():
        assert file_sha(ROOT/p['data_root']/Path(*t.split('.', 1))/'test.jsonl') == h, t
    if protected:
        for n, h in read(out/'previous_manifest.json')['files'].items():
            assert file_sha(ROOT/n) == h, 'Changed historical result: '+n
    return p


def prepare(scope):
    out = outdir(scope)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'protocol.json').exists():
        return verify(out, True)
    historical = ROOT/('reports/kernel_weight_t075_1200_crn' if scope == 'sample1200'
                       else 'reports/jev_frozen_kernel075_full20_v3')
    old = read(historical/'protocol.json')
    assert read(historical/'completion_audit.json')['passed']
    assert old['rho'] == 16. and old['eta'] == 1. and old['beta'] == .95 and old['weight_temperature'] == .75
    count = 1200 if scope == 'sample1200' else 55046
    mapping = read(historical/'mapping.json')
    requests = read(historical/'requests.json') if scope == 'sample1200' else rows(historical/'requests.jsonl')
    assert len(requests) == count == sum(old['samples'].values())
    byid = {r['request_id']: r['request'] for r in requests}
    assert len(byid) == count
    controls, protected = {}, dict(old['source_sha256'])
    for method in CONTROLS:
        controls[method] = {}
        for task in old['datasets']:
            if method == 'jev':
                root, actual = historical, JEV1200 if scope == 'sample1200' else JEVFULL
            else:
                root = ROOT/'reports/jev_choice_mixture1200' if scope == 'sample1200' else ROOT/read(historical/'baseline_sources.json')[task]
                actual = method
            controls[method][task] = dict(root=str(root.relative_to(ROOT)), method=actual)
            assert read(root/'completion_audit.json')['passed']
            for name in ['protocol.json', 'completion_audit.json']:
                protected[str((root/name).relative_to(ROOT))] = file_sha(root/name)
            folder = root/actual/task
            meta = read(folder/'complete.json')
            assert meta['samples'] == old['samples'][task]
            assert meta['input_sha256'] == old['data_sha256'][task]
            assert meta['protocol_sha256'] == file_sha(root/'protocol.json')
            for name, field in [('records.jsonl', 'records_sha256'), ('end_state.pt', 'end_state_sha256')]:
                assert file_sha(folder/name) == meta[field]
            for name in ['complete.json', 'records.jsonl', 'end_state.pt']:
                protected[str((folder/name).relative_to(ROOT))] = file_sha(folder/name)
    for task in old['datasets']:
        source = ROOT/old['data_root']/Path(*task.split('.', 1))/'test.jsonl'
        assert file_sha(source) == old['data_sha256'][task]
        data = rows(source)
        assert len(data) == len(mapping[task])
        assert all(byid[rid] == row['context'] for rid, row in zip(mapping[task], data))
    for name in ['protocol.json', 'summary.json', 'mapping.json', 'reference_rng.json', 'mixtures.json']:
        protected[str((historical/name).relative_to(ROOT))] = file_sha(historical/name)
    refs = read(historical/'reference_rng.json')
    if scope == 'full20':
        refs['cpu_rng_state'] = read(historical/'reference_rng_cpu.json')['cpu_rng_state']
    assert set(refs['requests']) == set(byid)
    protected['configs/jev_current_method.json'] = file_sha(ROOT/'configs/jev_current_method.json')
    # The only live routing input is this request text; labels remain in the original offline dataset.
    atomic(out/'requests.json', requests)
    atomic(out/'mapping.json', mapping)
    atomic(out/'reference_rng.json', refs)
    atomic(out/'controls.json', controls)
    atomic(out/'previous_manifest.json', dict(files=protected))
    if scope == 'sample1200':
        atomic(out/'original_partitions.json', read(historical/'original_partitions.json'))
    config = read(ROOT/'configs/kev_local_choice_v1.json')
    unique = {text_key(r['request']): r['request'] for r in requests}
    source = {n: file_sha(ROOT/n) for n in NEW_CODE+DEPENDENCIES}
    for n in ['reports/parameter_dpp_v1/parameter_kernel.npy', 'reports/parameter_dpp_v1/adapter_registry.json',
              'reports/jev_frozen_kernel075_full20_v3/question.json']:
        source[n] = file_sha(ROOT/n)
    files = ['requests.json', 'mapping.json', 'reference_rng.json', 'controls.json', 'previous_manifest.json']
    if scope == 'sample1200':
        files.append('original_partitions.json')
    p = dict(version='kev-choice-matched-benchmark-v1', scope=scope, methods=[METHOD],
        datasets=old['datasets'], families=old['families'], samples=old['samples'],
        data_root=old['data_root'], data_sha256=old['data_sha256'], generation=old['generation'],
        formal_generations=count, unique_choices=len(unique), experts=193,
        rho=16., eta=1., beta=.95, weight_temperature=.75, fusion=False,
        provider_identity=identity_fingerprint(config), kev_image=config['provider']['image_id'],
        inference_image=old['inference_image'], analysis_image=old['analysis_image'],
        rng='Per-request original official Jev experiment seed0/start offset; no new seed or tuning',
        rng_controls='Jev matched; historical four controls retain original distinct continuous RNG streams',
        scoring='Original first-line normalized EM; first QA reference; aliases reported only as sensitivity',
        aggregation='Equal subsets within family, then equal20 families; also same-source12 and BBH8',
        controls_reused=True, official_api_calls=0, score_calls=0, noul_calls=0,
        source_sha256=source, files={n:file_sha(out/n) for n in files},
        historical_exposure='Previously used1200 and outcome-selected task replacement; single seed; not independent holdout',
        expected_disk_policy='Pause below2GiB free; preserve all results, no automatic deletion',
        service_policy='GPU0 serial Choice then generation; stop/restart only owned Kev container; restore after generation')
    for name in NEW_CODE+DEPENDENCIES:
        target = out/'code_snapshot'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
    atomic(out/'protocol.json', p)
    return verify(out, True)


def decision_path(out, request):
    return out/'decisions'/(text_key(request)+'.json')


def route(out):
    from kev_choice_router import KevRouter
    p = verify(out)
    router = KevRouter()
    assert router.backend.fingerprint == p['provider_identity']
    unique = {text_key(r['request']):r['request'] for r in read(out/'requests.json')}
    started = time.time()
    for index, (key, request) in enumerate(unique.items()):
        stop(out)
        path = decision_path(out, request)
        if path.exists():
            d = read(path)
            assert d['request_sha256'] == digest(request) and d['provider_identity'] == p['provider_identity']
            assert d['protocol_sha256'] == file_sha(out/'protocol.json')
        else:
            if shutil.disk_usage(out).free < 2*(1 << 30):
                raise RuntimeError('Less than2GiB disk free; preserving results and stopping')
            begun = time.monotonic()
            d = router.route(request)
            d.update(protocol_sha256=file_sha(out/'protocol.json'), end_to_end_route_seconds=time.monotonic()-begun)
            atomic(path, d)
        atomic(out/'choice_status.json', dict(stage='routing', completed=index+1, expected=len(unique),
            stats=router.backend.stats(), elapsed_seconds=time.time()-started, updated_unix=time.time(),
            last_k=d['mixture']['k']))
        print('KEV_CHOICE', index+1, '/', len(unique), 'k', d['mixture']['k'], flush=True)
    atomic(out/'choice_complete.json', dict(passed=True, unique_choices=len(unique), stats=router.backend.stats()))


def routing_audit(out):
    from kev_choice_router import KevRouter
    p = verify(out)
    assert read(out/'choice_complete.json')['passed']
    router = KevRouter(replay_only=True)
    manifest, counts, errors = {}, [], []
    for r in read(out/'requests.json'):
        path = decision_path(out, r['request'])
        key = path.stem
        if key in manifest:
            continue
        old = read(path)
        assert old['protocol_sha256'] == file_sha(out/'protocol.json')
        current = router.route(r['request'])
        for name in ['request_sha256', 'provider_identity', 'raw_choice', 'dpp_probabilities', 'mixture', 'probability_conversion']:
            assert current[name] == old[name], (key, name)
        assert current['input_sha256'] == old['input_sha256']
        manifest[str(path.relative_to(out))] = file_sha(path)
        counts.append(old['mixture']['k'])
        errors.append(old['independent_weight_error'])
    assert len(counts) == p['unique_choices'] and router.backend.api_calls == 0
    atomic(out/'routing_manifest.json', dict(files=manifest))
    atomic(out/'routing_audit.json', dict(passed=True, choices=len(counts), stats=router.backend.stats(),
        no_network=True, independent_schur_weights_checked=True, raw_probabilities_preserved=True,
        k_mean=statistics.mean(counts), k_min=min(counts), k_max=max(counts), max_weight_error=max(errors)))


def evaluator(out, runtime, experiment=None):
    import torch
    from run_logo_baselines_v2 import Evaluation
    from jev_replaced20_scoring import SCORER
    from choice_dpp_reference_rng import cuda_state_bytes, decode_cuda_state
    experiment = experiment or out
    refs = read(experiment/'reference_rng.json')
    mapping = read(experiment/'mapping.json')
    requests = {r['request_id']:r['request'] for r in read(experiment/'requests.json')}
    manifest = read(experiment/'routing_manifest.json')['files']
    cpu = torch.tensor(refs['cpu_rng_state'], dtype=torch.uint8)

    class KevEvaluation(Evaluation):
        def __init__(self):
            super().__init__(out, METHOD, runtime=runtime, scorer=SCORER)

        def retrieve(self, dataset, index):
            path = decision_path(experiment, requests[mapping[dataset][index]])
            assert file_sha(path) == manifest[str(path.relative_to(experiment))]
            m = read(path)['mixture']
            return m['indices'], m['weights'], []

        def predict(self, row, index):
            stop(experiment)
            if index % 10 == 0 and shutil.disk_usage(experiment).free < 2*(1 << 30):
                raise RuntimeError('Less than2GiB disk free; stop before committing more generations')
            rid = mapping[row['_dataset']][index]
            assert row['context'] == requests[rid]
            ref = refs['requests'][rid]
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state(torch.tensor(cuda_state_bytes(0, ref['start_offset']), dtype=torch.uint8))
            r = super().predict(row, index)
            seed, end = decode_cuda_state(torch.cuda.get_rng_state().tolist())
            assert seed == 0 and end == ref['start_offset']+4*r['generated_tokens']
            assert torch.equal(torch.get_rng_state(), cpu)
            runtime.check_activation(r['indices'], r['weights'])
            r.update(request_id=rid, rng_seed=0, rng_start_offset=ref['start_offset'], rng_end_offset=end,
                     choice_provider='kev-native', decision_sha256=file_sha(decision_path(experiment, row['context'])))
            return r
    return KevEvaluation()


def gpu_chain(out):
    import numpy as np
    import torch
    from logo193_bf16_runtime import Runtime193
    from test_jev_semantic_gpu import check_packing
    from choice_dpp_reference_rng import cuda_state_bytes
    p = verify(out, True)
    assert read(out/'routing_audit.json')['passed']
    guard = torch.empty(512 << 20, dtype=torch.uint8, device='cuda')
    runtime = Runtime193()
    runtime.hook.remove()
    runtime.hidden = None
    del runtime.score_A, runtime.score_B, guard
    gc.collect()
    torch.cuda.empty_cache()
    assert runtime.model.generation_config.eos_token_id == 128001
    if not (out/'preflight/passed.json').exists():
        paths = list((out/'decisions').glob('*.json'))
        extremes = [max(paths, key=lambda f:read(f)['mixture']['k']),
                    max(paths, key=lambda f:max(read(f)['mixture']['weights']))]
        packing = []
        for path in extremes:
            m = read(path)['mixture']
            packing.append(check_packing(runtime, m['indices'], m['weights']))
        runtime.activate([])
        # Replay four original official Jev outputs with original weights and RNG.
        controls = read(out/'controls.json')['jev']
        oldmix = read(ROOT/controls[p['datasets'][0]]['root']/'mixtures.json')
        refs = read(out/'reference_rng.json')
        mapping = read(out/'mapping.json')
        replayed = []
        for task in ['adversarial_qa.dbert', 'dbpedia_14.dbpedia_14', 'bbh.boolean_expressions', 'bbh.word_sorting']:
            data = rows(ROOT/p['data_root']/Path(*task.split('.', 1))/'test.jsonl')
            c = controls[task]
            old = rows(ROOT/c['root']/c['method']/task/'records.jsonl')[0]
            rid = mapping[task][0]
            m = oldmix[rid]
            runtime.activate(m['indices'], m['weights'], fusion=False)
            runtime.check_activation(m['indices'], m['weights'])
            torch.set_rng_state(torch.tensor(refs['cpu_rng_state'], dtype=torch.uint8))
            torch.cuda.set_rng_state(torch.tensor(cuda_state_bytes(0, refs['requests'][rid]['start_offset']), dtype=torch.uint8))
            ids = runtime.ids(data[0]['context'])
            with torch.inference_mode():
                tokens = runtime.model.generate(input_ids=ids, max_new_tokens=256, do_sample=True,
                    temperature=.6, top_p=.9, top_k=50, pad_token_id=runtime.tokenizer.pad_token_id)[0, ids.shape[1]:].cpu().tolist()
            assert tokens == old['output_tokens'], task
            replayed.append(task)
        runtime.activate([])
        tasks = ['adversarial_qa.dbert', 'dbpedia_14.dbpedia_14', 'bbh.logical_deduction_three_objects']
        smoke = dict(p, smoke_only=True, datasets=tasks, samples={t:2 for t in tasks})
        full, resume = out/'preflight/uninterrupted', out/'preflight/resumed'
        for folder in [full, resume]:
            atomic(folder/'protocol.json', smoke)
        model = evaluator(full, runtime, out)
        for i, task in enumerate(tasks):
            assert model.evaluate(task, i)
        model = evaluator(resume, runtime, out)
        if not (resume/METHOD/tasks[0]/'complete.json').exists():
            assert not model.evaluate(tasks[0], 0, stop_after=1)
            with (resume/METHOD/tasks[0]/'records.jsonl').open('ab') as stream:
                stream.write(b'UNCOMMITTED_BAD_TAIL\xff\n')
        torch.rand(7, device='cuda'); torch.rand(7); np.random.rand(7); random.random()
        runtime.activate([])
        model = evaluator(resume, runtime, out)
        for i, task in enumerate(tasks):
            assert model.evaluate(task, i)
            a, b = [rows(folder/METHOD/task/'records.jsonl') for folder in [full, resume]]
            assert [{k:v for k,v in r.items() if k != 'seconds'} for r in a] == [{k:v for k,v in r.items() if k != 'seconds'} for r in b]
            x,y = [torch.load(folder/METHOD/task/'end_state.pt', map_location='cpu', weights_only=True) for folder in [full,resume]]
            for key in ['cpu_rng', 'cuda_rng']:
                assert torch.equal(x[key], y[key])
            for key in ['active', 'numpy_rng', 'python_rng']:
                assert x[key] == y[key]
        # Base before/after actual Kev mixture, same frozen RNG.
        task = tasks[0]
        row = rows(ROOT/p['data_root']/Path(*task.split('.', 1))/'test.jsonl')[0]
        rid = mapping[task][0]
        m = read(decision_path(out, row['context']))['mixture']
        base_tokens = []
        for indices, weights in [([], []), (m['indices'], m['weights']), ([], [])]:
            runtime.activate(indices, weights, fusion=False)
            runtime.check_activation(indices, weights)
            torch.set_rng_state(torch.tensor(refs['cpu_rng_state'], dtype=torch.uint8))
            torch.cuda.set_rng_state(torch.tensor(cuda_state_bytes(0, refs['requests'][rid]['start_offset']), dtype=torch.uint8))
            ids = runtime.ids(row['context'])
            with torch.inference_mode():
                base_tokens.append(runtime.model.generate(input_ids=ids, max_new_tokens=256, do_sample=True,
                    temperature=.6, top_p=.9, top_k=50, pad_token_id=runtime.tokenizer.pad_token_id)[0,ids.shape[1]:].cpu().tolist())
        assert base_tokens[0] == base_tokens[2]
        atomic(out/'preflight/passed.json', dict(passed=True, packing=packing, old_jev_full_tokens_replayed=replayed,
            resume_tokens_and_rng_identical=True, bad_tail_recovered=True, base_isolation=True, generations=19,
            physical_gpu=int(os.environ['JEV_PHYSICAL_GPU'])))
    runtime.activate([])
    model = evaluator(out, runtime)
    for i, task in enumerate(p['datasets']):
        assert model.evaluate(task, i)
    atomic(out/METHOD/'done.json', dict(complete=True, samples=p['formal_generations'], memory=runtime.memory(),
        protocol_sha256=file_sha(out/'protocol.json')))
    atomic(out/METHOD/'status.json', dict(status='complete', total_completed=p['formal_generations'],
        total_expected=p['formal_generations'], updated_unix=time.time()))


def aggregate(values, p):
    families = sorted(set(p['families'].values()))
    family = {f:statistics.mean(statistics.mean(values[t]) for t in p['datasets'] if p['families'][t] == f) for f in families}
    return dict(macro=statistics.mean(family.values()),
        same_source=statistics.mean(v for f,v in family.items() if not f.startswith('bbh.')),
        bbh=statistics.mean(v for f,v in family.items() if f.startswith('bbh.')), families=family)


def paired(new, old, p):
    import numpy as np
    rng = np.random.default_rng(20261112)
    per, wins, ties, losses = {}, 0, 0, 0
    for task in p['datasets']:
        delta = np.asarray(new[task])-np.asarray(old[task])
        n = len(delta)
        counts = [int((delta<0).sum()), int((delta==0).sum()), int((delta>0).sum())]
        losses += counts[0]; ties += counts[1]; wins += counts[2]
        draws = rng.multinomial(n, np.asarray(counts)/n, size=2000)
        per.setdefault(p['families'][task], []).append((draws[:,2]-draws[:,0])/n)
    samples = np.mean([np.mean(v, axis=0) for v in per.values()], axis=0)
    return dict(delta=aggregate(new,p)['macro']-aggregate(old,p)['macro'],
        ci95=np.quantile(samples,[.025,.975]).tolist(), wins=wins,ties=ties,losses=losses)


def write_csv(path, items):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(items[0]))
        writer.writeheader(); writer.writerows(items)


def analyze(out):
    import numpy as np
    from transformers import AutoTokenizer
    from jev_replaced20_scoring import score
    p = verify(out, True)
    assert read(out/METHOD/'done.json')['complete']
    tokenizer = AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B', local_files_only=True)
    controls, mapping = read(out/'controls.json'), read(out/'mapping.json')
    refs = read(out/'reference_rng.json')['requests']
    arrays, details, kstats, unit = {}, [], {}, []
    for method in CONTROLS+['kev']:
        arrays[method], ks, seconds = {}, [], []
        for task in p['datasets']:
            c = controls[method][task] if method != 'kev' else dict(root=str(out.relative_to(ROOT)), method=METHOD)
            root = ROOT/c['root']
            folder = root/c['method']/task
            meta, records = read(folder/'complete.json'), rows(folder/'records.jsonl')
            assert meta['protocol_sha256'] == file_sha(root/'protocol.json')
            assert file_sha(folder/'records.jsonl') == meta['records_sha256']
            assert file_sha(folder/'end_state.pt') == meta['end_state_sha256']
            data = rows(ROOT/p['data_root']/Path(*task.split('.',1))/'test.jsonl')
            assert len(records) == len(data) == p['samples'][task]
            assert meta['input_sha256'] == p['data_sha256'][task]
            values = []
            for index, (record, row) in enumerate(zip(records,data)):
                assert record['index'] == index
                rid = mapping[task][index]
                decoded = tokenizer.decode(record['output_tokens'], skip_special_tokens=True).strip()
                result = score(decoded, row['completion'], task)
                assert record['prediction'] == result['scored_text'] and record['score'] == result['primary']
                ids = np.asarray(tokenizer.encode(row['context'],truncation=True,max_length=2048), dtype=np.int64)
                assert hashlib.sha256(ids.tobytes()).hexdigest() == record['input_ids_sha256']
                assert len(ids) == record['input_tokens']
                assert 1 <= record['generated_tokens'] == len(record['output_tokens']) <= 256
                if method == 'kev':
                    path = decision_path(out,row['context'])
                    d = read(path)
                    assert record['decision_sha256'] == file_sha(path)
                    assert record['indices'] == d['mixture']['indices'] and record['weights'] == d['mixture']['weights']
                if method in ['kev','jev']:
                    assert record['rng_seed'] == 0 and record['rng_start_offset'] == refs[rid]['start_offset']
                    assert record['rng_end_offset'] == refs[rid]['start_offset']+4*record['generated_tokens']
                k = len(record['indices'])
                ks.append(k); seconds.append(record['seconds']); values.append(float(result['primary']))
                details.append(dict(method=method,task=task,family=p['families'][task],request_id=rid,
                    em=float(result['primary']),all_alias=float(result['all_alias_sensitivity']),k=k,
                    generation_seconds=record['seconds'],generated_tokens=record['generated_tokens']))
            assert math.isclose(statistics.mean(values),meta['average'],abs_tol=1e-12)
            arrays[method][task] = values
            unit.append(dict(method=method,task=task,family=p['families'][task],n=len(values),em=statistics.mean(values)))
        kstats[method] = dict(k_mean=statistics.mean(ks),k_min=min(ks),k_max=max(ks),generation_seconds=sum(seconds))
    comparison = out/'comparison'
    comparison.mkdir(exist_ok=True)
    totals = {m:aggregate(a,p) for m,a in arrays.items()}
    comparisons = {m:paired(arrays['kev'],arrays[m],p) for m in CONTROLS}
    family_rows = [dict(family=f,**{m:totals[m]['families'][f] for m in totals}) for f in sorted(set(p['families'].values()))]
    write_csv(comparison/'request_scores.csv', details)
    write_csv(comparison/'subset_scores.csv', unit)
    write_csv(comparison/'family_scores.csv', family_rows)
    atomic(out/'summary.json',dict(complete=True,requests=p['formal_generations'],families=20,methods=LABELS,
        totals=totals,comparisons=comparisons,behavior=kstats,records_audited=len(details),official_api_calls=0,
        historical_controls_reused=True,single_seed=True,independent_holdout=False))
    report = ['# Kev-4B Choice matched comparison','',
        f"Requests: {p['formal_generations']}; 20 families / 24 subsets; original193 pool.", '',
        '| Method | Macro20 EM % | Same-source12 % | BBH8 % | Mean k |',
        '|---|---:|---:|---:|---:|']
    for m in totals:
        t = totals[m]
        report.append(f"| {LABELS[m]} | {100*t['macro']:.4f} | {100*t['same_source']:.4f} | {100*t['bbh']:.4f} | {kstats[m]['k_mean']:.3f} |")
    report += ['', '| Kev minus control | Macro difference pp | Paired95% CI pp | Win / tie / loss |',
               '|---|---:|---:|---:|']
    for m,c in comparisons.items():
        report.append(f"| {LABELS[m]} | {100*c['delta']:+.4f} | [{100*c['ci95'][0]:+.4f}, {100*c['ci95'][1]:+.4f}] | {c['wins']} / {c['ties']} / {c['losses']} |")
    report += ['', 'Only Choice provider changed; rho16/eta1/beta.95, Kernel Tw=.75 and native BF16 Mixture kept.',
        'Raw Kev four-decimal probabilities retained; p/sum(p) supplied only to strict DPP; no tuning or k cap.',
        'Official Jev and Kev use identical per-request sampling starts. Other four controls retain historical RNG streams.',
        'Historical controls reused without new generation. Outcome-selected replacement tasks, prior1200 exposure, single seed.',
        'Paired within-subset bootstrap2000, equal families, uncorrected comparisons; not independent confirmation.',
        'Generation timing spans different runs and GPU contention; not a controlled speed benchmark.',
        'Full source/record/input/token/scoring checks precede this report. See independent_audit.json for independent verification.', '']
    (out/'final_report.md').write_text('\n'.join(report))
    # Standalone comparison artifact, suitable for sharing; CSV remains the numeric source.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(totals)
    fig, ax = plt.subplots(figsize=(13,10))
    ax.axis('off')
    table_data = [[r['family']]+[f"{100*r[m]:.2f}" for m in names] for r in family_rows]
    table_data.append(['Macro20']+[f"{100*totals[m]['macro']:.2f}" for m in names])
    table = ax.table(cellText=table_data,colLabels=['Family','Base','Retriever','LoGo N','LoGo E','Jev','Kev'],
        loc='center',cellLoc='center',colWidths=[.31]+[.11]*6)
    table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1,1.65)
    for row in range(len(table_data)+1):
        table[row,6].set_facecolor('#fff1c9')
    ax.set_title(f"Kev-4B Choice / DPP / dynamic weights — {p['formal_generations']:,} requests",pad=20)
    fig.tight_layout()
    fig.savefig(comparison/'result_table.png',dpi=220)
    fig.savefig(comparison/'result_table.pdf')
    plt.close(fig)
    atomic(out/'completion_audit.json',dict(passed=True,records=len(details),all_tokens_decoded_and_rescored=True,
        inputs_weights_rng_checked=True,protected_artifacts_unchanged=True,protocol_sha256=file_sha(out/'protocol.json')))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare','route','routing-audit','gpu-chain','analyze'])
    parser.add_argument('--scope',choices=list(ROOTS),required=True)
    args = parser.parse_args()
    out = outdir(args.scope)
    if args.stage == 'prepare':
        prepare(args.scope)
    else:
        {'route':route,'routing-audit':routing_audit,'gpu-chain':gpu_chain,'analyze':analyze}[args.stage](out)


if __name__ == '__main__':
    main()
