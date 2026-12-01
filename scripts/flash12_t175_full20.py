"""Independent full55046 Flash1.2 Choice T1.75 experiment; old results stay frozen."""
import argparse
import concurrent.futures as futures
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import time

from kev_local_backend import atomic, digest, ordered_digest, file_sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/flash12_t175_full20_v1'
JEV = ROOT / 'reports/jev_frozen_kernel075_full20_v3'
TEMP = ROOT / 'reports/flash12_temperature1200_v3'
METHOD = 'flash12_t175_choice_dpp_kernel075'
BASELINES = ['base', 'loraretriever', 'logo_norm', 'logo_entropy', 'jev_frozen_choice_dpp_kernel075']
ALL = BASELINES + [METHOD]
T0 = 1.5539092221462472
TEMPERATURE = 1.75
CODE = ['scripts/flash12_t175_full20.py', 'scripts/flash12_t175_full20_native.py',
        'scripts/continue_flash12_t175_full20.py', 'tests/test_flash12_t175_full20.py',
        'scripts/run_jev_frozen_full20_v3.py', 'scripts/prepare_jev_frozen_full20_v3.py',
        'scripts/flash12_temperature_experiment_v3.py', 'scripts/parameter_dpp_quality_floor.py',
        'scripts/parameter_dpp_refinement.py', 'scripts/choice_kernel_weights.py',
        'scripts/kernel_weight_temperature.py', 'scripts/logo193_bf16_runtime.py',
        'scripts/logo_bf16_runtime.py', 'scripts/run_logo_baselines_v2.py',
        'scripts/jev_replaced20_scoring.py', 'scripts/choice_dpp_reference_rng.py']


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def text_key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def stop():
    if (OUT / 'stop_requested.json').exists():
        raise RuntimeError('This experiment was stopped')
    assert shutil.disk_usage(OUT).free > (512 << 20), 'Preserve checkpoints: disk reserve reached'


def verify():
    stop()
    p = read(OUT / 'protocol.json')
    for name, h in p['source_sha256'].items():
        assert file_sha(ROOT / name) == h, name
    for name, h in p['files'].items():
        assert file_sha(OUT / name) == h, name
    return p


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'protocol.json').exists():
        return verify()
    assert shutil.disk_usage(OUT).free > (8 << 30)
    for n in ['completion_audit.json', 'independent_completion_audit.json', 'delivery_audit.json']:
        assert read(JEV / n)['passed']
    for n, h in read(JEV / 'delivery_audit.json')['files'].items():
        assert file_sha(JEV / n) == h, n
    assert read(TEMP / 'independent_audit.json')['passed']
    p = read(JEV / 'protocol.json')
    assert p['total_per_method'] == 55046 and len(p['datasets']) == 24
    old = rows(JEV / 'requests.jsonl')
    unique = {text_key(r['request']): r['request'] for r in old}
    assert len(old) == 55046 and len(unique) == 55020
    names = ['requests.jsonl', 'mapping.json', 'reference_rng.json', 'reference_rng_cpu.json',
             'baseline_sources.json', 'baseline_manifest.json', 'question.json', 'unique_choice_inputs.jsonl']
    for n in names:
        shutil.copyfile(JEV / n, OUT / n)
    controls = read(JEV / 'baseline_manifest.json')['files']
    for task in p['datasets']:
        for n in ['records.jsonl', 'complete.json', 'end_state.pt']:
            path = JEV / BASELINES[-1] / task / n
            controls[str(path.relative_to(ROOT))] = file_sha(path)
        path = ROOT / p['data_root'] / Path(*task.split('.', 1)) / 'test.jsonl'
        assert file_sha(path) == p['data_sha256'][task]
        controls[str(path.relative_to(ROOT))] = file_sha(path)
    for n in ['protocol.json', 'summary.json', 'delivery_audit.json', 'comparison/request_scores.csv']:
        controls[str((JEV / n).relative_to(ROOT))] = file_sha(JEV / n)
    for n, h in controls.items():
        assert file_sha(ROOT / n) == h, n
    atomic(OUT / 'protected_sources.json', {'files': controls})
    # Reuse only exact native Choice outputs. Full-run generation RNG differs from subset1200.
    source = read(TEMP / 'shared/source_choices.json')
    subset = read(TEMP / 'shared/requests.json')
    reuse = {}
    question = read(OUT / 'question.json')
    for r in subset:
        key = text_key(r['request'])
        assert key in unique and unique[key] == r['request']
        ref = source[r['request_id']]
        path = ROOT / ref['cache_reference']
        assert file_sha(path) == ref['cache_sha256']
        c = read(path); content = dict(c); checksum = content.pop('record_sha256')
        assert digest(content) == checksum == ref['record_sha256']
        payload = dict(state={'request': r['request']}, questions=question)
        assert c['payload'] == payload and ordered_digest(c['payload']) == ordered_digest(payload)
        reuse[key] = dict(source=ref, old_request_id=r['request_id'])
    assert len(reuse) == 1200
    atomic(OUT / 'reused_choices.json', reuse)
    config = read(ROOT / 'configs/pplx_local_choice_v1.json')
    for n, h in config['artifact_sha256'].items():
        assert file_sha(ROOT / n) == h, n
    deps = {n: file_sha(ROOT / n) for n in CODE}
    deps.update(config['artifact_sha256'])
    deps['configs/pplx_local_choice_v1.json'] = file_sha(ROOT / 'configs/pplx_local_choice_v1.json')
    deps['scripts/plot_jev_full20_results.py'] = file_sha(ROOT / 'scripts/plot_jev_full20_results.py')
    atomic(OUT / 'native_profile.json', config)
    names += ['protected_sources.json', 'reused_choices.json', 'native_profile.json']
    p.update(version='flash12-t175-full20-v1', methods=[METHOD], comparison_methods=ALL,
             status='execution_ready', scope='User-authorized exact jev_full20_subset_metrics.png dataset',
             choice_temperature=TEMPERATURE, native_choice_temperature=T0, physical_gpu=0,
             native_image=config['provider']['image_id'], formal_generations=55046,
             reused_baseline_generations=275230, expected_unique_choices=55020,
             expected_new_native_choices=53820, reused_native_choices=1200,
             only_changed_method='Native Flash1.2 BF16 probabilities -> same frozen FP64 T1.75 calibration -> frozen DPP/Kernel075',
             choice_batch_size=1, fast=False, truncate=False, weight_temperature=.75,
             rng='Exact full-run per-request Base start offsets, shared with full Jev; historical other controls have original distinct streams',
             independent_holdout=False, subset1200_in_full_data=True,
             source_sha256=deps, files={n: file_sha(OUT / n) for n in names},
             created_unix=time.time())
    atomic(OUT / 'protocol.json', p)
    for n in CODE:
        dest = OUT / 'code_snapshot' / n
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / n, dest)
    return verify()


def validate_choice(c, key, question_hash):
    content = dict(c); checksum = content.pop('record_sha256')
    assert digest(content) == checksum
    assert c['choice_key'] == key and c['question_ordered_sha256'] == question_hash
    assert c['native_temperature'] == T0 and c['revision'] == '9ff7cf9838e59df461c276b7699d56b244d2af58'
    p = c['native_probabilities']
    assert len(p) == 193 and all(math.isfinite(v) and v > 0 for v in p.values())
    assert math.isclose(math.fsum(p.values()), 1., abs_tol=1e-10)
    return p


_K = None
_IDS = None


def route_one(key):
    global _K, _IDS
    import numpy as np
    from flash12_temperature_experiment_v3 import calibrate, route
    if _K is None:
        _K = np.load(ROOT / 'reports/parameter_dpp_v1/parameter_kernel.npy')
        _IDS = [r['expert_id'] for r in read(ROOT / 'reports/parameter_dpp_v1/adapter_registry.json')]
    rawfile = OUT / 'native_choices' / (key + '.json')
    raw = read(rawfile)
    p = validate_choice(raw, key, ordered_digest(read(OUT / 'question.json')))
    assert list(p) == _IDS
    calibrated = calibrate(p, TEMPERATURE)
    d = route(calibrated, _K, _IDS)
    d.update(choice_key=key, native_choice_sha256=file_sha(rawfile), choice_temperature=TEMPERATURE,
             protocol_sha256=file_sha(OUT / 'protocol.json'), calibrated_probabilities=calibrated)
    # Independent weight identity: inverse diagonal, not the frozen implementation's inverse call.
    ix = d['mixture']['indices']; sub = _K[np.ix_(ix, ix)]
    inverse_diag = np.linalg.solve(sub, np.eye(len(ix))).diagonal()
    novelty = 1 / inverse_diag
    z = np.log(novelty / (1 + novelty)) / .75
    weights = np.exp(z - np.logaddexp.reduce(z))
    error = float(np.max(np.abs(weights - d['mixture']['weights'])))
    assert error < 1e-12
    d['independent_weight_max_error'] = error
    atomic(OUT / 'selection_cache' / (key + '.json'), d)
    return key


def routing():
    import numpy as np
    verify()
    jobs = rows(OUT / 'unique_choice_inputs.jsonl')
    pending = {r['choice_key'] for r in jobs}
    (OUT / 'selection_cache').mkdir(exist_ok=True)
    for path in (OUT / 'selection_cache').glob('*.json'):
        d = read(path); assert d['protocol_sha256'] == file_sha(OUT / 'protocol.json')
        pending.discard(path.stem)
    begun = time.time()
    with futures.ProcessPoolExecutor(max_workers=4) as pool:
        while pending:
            stop()
            ready = [r['choice_key'] for r in jobs if r['choice_key'] in pending and
                     (OUT / 'native_choices' / (r['choice_key'] + '.json')).exists()][:64]
            if ready:
                for key in pool.map(route_one, ready, chunksize=1):
                    pending.remove(key)
            else:
                time.sleep(10)
            atomic(OUT / 'routing_status.json', dict(complete=False, completed_unique=55020-len(pending),
                   expected_unique=55020, elapsed_seconds=time.time()-begun, updated_unix=time.time()))
    mixes = {}; manifest = {}; memo = {}; errors = []; old_matches = 0
    reused = read(OUT / 'reused_choices.json')
    for r in rows(OUT / 'requests.jsonl'):
        key = text_key(r['request'])
        if key not in memo:
            path = OUT / 'selection_cache' / (key + '.json'); d = read(path)
            assert d['native_choice_sha256'] == file_sha(OUT / 'native_choices' / (key + '.json'))
            memo[key] = d['mixture']; errors.append(d['independent_weight_max_error'])
            manifest[str(path.relative_to(OUT))] = file_sha(path)
            if key in reused:
                old = read(TEMP / 't175/decisions' / (reused[key]['old_request_id'] + '.json'))['mixture']
                got = memo[key]
                assert got['indices'] == old['indices']
                assert np.max(np.abs(np.asarray(got['weights'])-old['weights'])) < 1e-14
                assert np.array_equal(np.asarray(got['weights'], dtype=np.float32), np.asarray(old['weights'], dtype=np.float32))
                old_matches += 1
        mixes[r['request_id']] = memo[key]
    assert len(mixes) == 55046 and old_matches == 1200
    atomic(OUT / 'mixtures.json', mixes)
    atomic(OUT / 'routing_manifest.json', {'files': manifest})
    atomic(OUT / 'routing_audit.json', dict(passed=True, unique_choices=55020, requests=55046,
           historical_t175_sets_and_actual_FP32_coefficients_equal=old_matches,
           independent_kernel_weight_max_error=max(errors), mixtures_sha256=file_sha(OUT / 'mixtures.json'),
           k_mean=statistics.mean(m['k'] for m in mixes.values()), k_max=max(m['k'] for m in mixes.values())))
    atomic(OUT / 'routing_status.json', dict(complete=True, completed_unique=55020, requests=55046))


def bound_engine():
    import run_jev_frozen_full20_v3 as e
    # Bind globals only in this process; frozen scientific sources remain byte-identical.
    e.OUT = OUT; e.METHOD = METHOD; e.verify = verify; e.stop = stop
    return e


def generation():
    assert os.environ['JEV_PHYSICAL_GPU'] == '0'
    verify(); assert read(OUT / 'choice_audit.json')['passed']
    assert read(OUT / 'routing_audit.json')['passed']
    e = bound_engine()
    if not (OUT / 'adaptation_passed.json').exists():
        e.adapt()
    if not (OUT / 'preflight/passed.json').exists():
        e.preflight()
    e.run()


def csvwrite(path, data):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)


def analyze():
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from jev_replaced20_scoring import score
    from choice_dpp_reference_rng import decode_cuda_state
    e = bound_engine(); p = verify()
    assert read(OUT / METHOD / 'done.json')['complete']
    tokenizer = AutoTokenizer.from_pretrained(ROOT / 'models/Llama-3.1-8B', local_files_only=True)
    mapping = read(OUT / 'mapping.json'); refs = read(OUT / 'reference_rng.json')['requests']
    mix = read(OUT / 'mixtures.json'); values = {}; details = []; units = []; prior = None; active = []
    for task in p['datasets']:
        loc = OUT / METHOD / task; meta = read(loc / 'complete.json'); rr = rows(loc / 'records.jsonl')
        data = rows(ROOT / p['data_root'] / Path(*task.split('.', 1)) / 'test.jsonl')
        assert len(rr) == len(data) == p['samples'][task]
        assert meta['protocol_sha256'] == file_sha(OUT / 'protocol.json') and meta['input_sha256'] == p['data_sha256'][task]
        assert meta['records_sha256'] == file_sha(loc / 'records.jsonl') and meta['end_state_sha256'] == file_sha(loc / 'end_state.pt')
        assert meta['predecessor_end_state_sha256'] == prior; prior = meta['end_state_sha256']
        a = []
        for i, (r, row) in enumerate(zip(rr, data)):
            rid = mapping[task][i]; m = mix[rid]
            assert r['index'] == i and r['request_id'] == rid and r['previous_active'] == active
            assert r['indices'] == m['indices'] and r['weights'] == m['weights']
            active = r['indices']
            text = tokenizer.decode(r['output_tokens'], skip_special_tokens=True).strip()
            sc = score(text, row['completion'], task)
            assert r['prediction'] == sc['scored_text'] and r['score'] == sc['primary']
            ids = np.asarray(tokenizer.encode(row['context'], truncation=True, max_length=2048), dtype=np.int64)
            assert hashlib.sha256(ids.tobytes()).hexdigest() == r['input_ids_sha256'] and len(ids) == r['input_tokens']
            assert 0 < r['generated_tokens'] == len(r['output_tokens']) <= 256
            assert r['rng_seed'] == 0 and r['rng_start_offset'] == refs[rid]['start_offset']
            assert r['rng_end_offset'] == refs[rid]['start_offset'] + 4*r['generated_tokens']
            a.append(float(sc['primary']))
            details.append(dict(method=METHOD, task=task, family=p['families'][task], request_id=rid,
                                index=i, em=r['score'], all_alias=sc['all_alias_sensitivity'], k=m['k']))
        assert math.isclose(statistics.mean(a), meta['average'], abs_tol=1e-12)
        state = torch.load(loc / 'end_state.pt', map_location='cpu', weights_only=True)
        assert state['active'] == active and state['method'] == METHOD
        assert decode_cuda_state(state['cuda_rng'].tolist()) == (0, rr[-1]['rng_end_offset'])
        assert state['cpu_rng'].tolist() == read(OUT / 'reference_rng_cpu.json')['cpu_rng_state']
        values[task] = a
        units.append(dict(method=METHOD, task=task, family=p['families'][task], n=len(a), em=statistics.mean(a)))
        atomic(OUT / 'analysis_status.json', dict(task=task, new_records_checked=len(details)))
    assert len(details) == 55046
    # Baselines already independently decoded/scored; verify every immutable source then reuse exact rows.
    for n, h in read(OUT / 'protected_sources.json')['files'].items():
        assert file_sha(ROOT / n) == h, n
    arrays = {m: {t: [] for t in p['datasets']} for m in BASELINES}
    control_rows = []
    with (JEV / 'comparison/request_scores.csv').open() as f:
        for r in csv.DictReader(f):
            m = r['method']; task = r['task']; i = int(r['index'])
            assert r['request_id'] == mapping[task][i] and i == len(arrays[m][task])
            arrays[m][task].append(float(r['em'])); control_rows.append(r)
    assert len(control_rows) == 275230
    arrays[METHOD] = values
    totals = {m: e.aggregate(v, p) for m, v in arrays.items()}
    old = read(JEV / 'summary.json')['totals']
    for m in BASELINES:
        assert totals[m] == old[m]
        for t, a in arrays[m].items():
            units.append(dict(method=m, task=t, family=p['families'][t], n=len(a), em=statistics.mean(a)))
    comparisons = {m: e.paired_delta(values, arrays[m], p) for m in BASELINES}
    dest = OUT / 'comparison'; dest.mkdir(exist_ok=True)
    csvwrite(dest / 'request_scores.csv', control_rows + details)
    csvwrite(dest / 'unit_scores.csv', units)
    csvwrite(dest / 'family_scores_percent.csv', [dict(family=f, **{m:100*totals[m]['families'][f] for m in ALL}) for f in sorted(totals[METHOD]['families'])])
    csvwrite(dest / 'method_summary_percent.csv', [dict(method=m, macro20=100*totals[m]['macro'], non_BBH12=100*totals[m]['same_source'], BBH8=100*totals[m]['bbh']) for m in ALL])
    summary = dict(complete=True, requests=55046, families=20, subsets=24, totals=totals, comparisons=comparisons,
                   methods=ALL, new_formal_generations=55046, reused_baseline_generations=275230,
                   only_GPU0=True, choice_temperature=1.75, weight_temperature=.75,
                   records_audited=330276, baselines_revalidated_by_frozen_hashes=True,
                   single_seed=True, independent_holdout=False, baseline_cross_run=True)
    atomic(OUT / 'summary.json', summary)
    lines = ['# Flash v1.2 T=1.75：原全量20任务公平对照', '',
             '55,046条请求／24子集。新生成55,046条，五组既有对照275,230条逐记录对齐；原输入、评分与DPP/Kernel Tw=.75均保持。', '',
             '| 方法 | 20任务宏EM% | 非BBH12% | BBH8% |', '|---|---:|---:|---:|']
    for m in ALL:
        t = totals[m]; lines.append(f"| {m} | {100*t['macro']:.4f} | {100*t['same_source']:.4f} | {100*t['bbh']:.4f} |")
    lines += ['', '| Flash T1.75 相对对照 | 宏EM差pp | 配对95%区间pp | 胜/平/负 |', '|---|---:|---|---|']
    for m, c in comparisons.items():
        lines.append(f"| {m} | {100*c['delta']:+.4f} | [{100*c['ci95'][0]:+.4f},{100*c['ci95'][1]:+.4f}] | {c['wins']}/{c['ties']}/{c['losses']} |")
    lines += ['', '子集内样本平均、家族内子集等权、20家族等权。原规范化首行EM/QA首参考；未改格式宽容度。',
              'Flash与Jev及来源Base逐请求随机数起点相同；其他历史基线保留各自原始流，不能称所有方法共同随机数。',
              '本轮包含已用于T1.75筛选的1200历史请求，任务也有历史选择，单seed／多重比较未校正；不是独立验证集。']
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n')
    # Scientific table artifact with all24 subsets and all20 family scores.
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for mode in ['family', 'subset']:
        keys = sorted(totals[METHOD]['families']) if mode == 'family' else p['datasets']
        cells = [[k] + [f"{100*(totals[m]['families'][k] if mode=='family' else statistics.mean(arrays[m][k])):.2f}" for m in ALL] for k in keys]
        cells.append(['Macro20'] + [f"{100*totals[m]['macro']:.2f}" for m in ALL])
        fig, ax = plt.subplots(figsize=(17, .34*len(cells)+1.8)); ax.axis('off')
        table = ax.table(cellText=cells, colLabels=['Task', 'Base', 'LoRARetriever', 'LoGo Norm', 'LoGo Entropy', 'Jev', 'Flash1.2 T1.75'],
                         colWidths=[.34]+[.11]*6, cellLoc='center', loc='center')
        table.auto_set_font_size(False); table.set_fontsize(8); table.scale(1, 1.5)
        for ext in ['png', 'pdf']:
            fig.savefig(dest / ('flash12_t175_full20_' + mode + '_metrics.' + ext), dpi=180, bbox_inches='tight')
        plt.close(fig)
    atomic(OUT / 'completion_audit.json', dict(passed=True, new_records_redecoded_rescored=55046,
           old_records_hash_validated=275230, checkpoint_chains=24, total_comparison_records=330276,
           choice_audit_sha256=file_sha(OUT / 'choice_audit.json'), routing_audit_sha256=file_sha(OUT / 'routing_audit.json')))


def seal():
    verify()
    for n in ['choice_audit.json', 'routing_audit.json', 'completion_audit.json']:
        assert read(OUT / n)['passed']
    for n, h in read(OUT / 'protected_sources.json')['files'].items():
        assert file_sha(ROOT / n) == h, n
    files = {}
    for path in OUT.rglob('*'):
        if path.is_file() and path.name not in ['delivery_manifest.json', 'controller_status.json', 'controller.log', 'controller.lock', 'launch.json'] and not path.name.endswith('.tmp'):
            files[str(path.relative_to(OUT))] = file_sha(path)
    atomic(OUT / 'delivery_manifest.json', dict(passed=True, complete=True, files=files,
           formal_generations=55046, only_GPU0=True, visual_review_pending=True, created_unix=time.time()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['prepare', 'routing', 'generation', 'analyze', 'seal'])
    globals()[ap.parse_args().stage]()
