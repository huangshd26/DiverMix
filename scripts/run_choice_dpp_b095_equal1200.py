"""Beta=.95 equal Mixture, matched request-level RNG to frozen beta1 equal outputs."""
import argparse
import collections
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time
import numpy as np
from choice_dpp_b095_equal_routing import select
from choice_dpp_reference_rng import build_reference_plan, cuda_state_bytes, decode_cuda_state
from run_choice_dpp_r16_prob1200 import read, sha, rows, save, csvsave, aggregate, bootstrap_delta

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'reports/jev_choice_mixture1200'
EQUAL = ROOT/'reports/choice_dpp_r16_equal1200'
NORM = ROOT/'reports/choice_dpp_r16_prob1200'
FLOOR = ROOT/'reports/parameter_dpp_quality_floor_v1'
PARAM = ROOT/'reports/parameter_dpp_v1'
CHOICE = ROOT/'reports/jev_choice_replaced20_v2_openrouter1200'
OUT = ROOT/'reports/choice_dpp_b095_equal1200_crn'
EQUAL_METHOD = 'jev_choice_dpp_r16_e1_equal'
NORM_METHOD = 'jev_choice_dpp_r16_e1_prob'
METHOD = 'jev_choice_dpp_r16_e1_b095_equal_crn'
BASELINES = ['base', 'loraretriever', 'logo_norm', 'logo_entropy', 'jev_choice_mixture']
COMPARATORS = BASELINES+[EQUAL_METHOD, NORM_METHOD]
ALL = COMPARATORS+[METHOD]
PRETTY = ['Base', 'LoRARetriever', 'LoGo Norm', 'LoGo Entropy', 'Choice probability Mixture',
          'DPP beta1 equal', 'DPP beta1 Choice-prob', 'DPP beta0.95 equal (matched RNG)']
CODE = ['scripts/run_choice_dpp_b095_equal1200.py', 'scripts/continue_choice_dpp_b095_equal1200.py',
        'scripts/audit_choice_dpp_b095_equal1200.py', 'scripts/choice_dpp_b095_equal_routing.py',
        'scripts/choice_dpp_reference_rng.py', 'scripts/parameter_dpp_quality_floor.py',
        'tests/test_choice_dpp_b095_equal.py', 'scripts/run_choice_dpp_r16_prob1200.py',
        'scripts/parameter_dpp.py', 'scripts/parameter_dpp_refinement.py',
        'scripts/run_logo_baselines_v2.py', 'scripts/logo193_bf16_runtime.py',
        'scripts/logo_bf16_runtime.py', 'scripts/test_jev_semantic_gpu.py',
        'scripts/jev_replaced20_scoring.py', 'scripts/logo193_scoring.py',
        'scripts/logo_author_eval_protocol.py', 'scripts/logo193_topk_audit.py']


def location(method):
    return OUT if method == METHOD else EQUAL if method == EQUAL_METHOD else NORM if method == NORM_METHOD else SOURCE


def stop():
    if (OUT/'stop_requested.json').exists(): raise RuntimeError('Own experiment stop requested')


def assert_floor_replay(actual, expected):
    """Require identical selections/operations; permit float tails across BLAS builds."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual) == set(expected)
        return max([assert_floor_replay(actual[k], expected[k]) for k in expected] or [0.])
    if isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected)
        return max([assert_floor_replay(a, b) for a, b in zip(actual, expected)] or [0.])
    if isinstance(expected, float):
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool)
        assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9), (actual, expected)
        return abs(actual-expected)
    assert actual == expected and type(actual) is type(expected), (actual, expected)
    return 0.


def verify():
    stop(); p = read(OUT/'protocol.json')
    for n, h in p['source_sha256'].items(): assert sha(ROOT/n) == h, n
    for n, h in p['files'].items(): assert sha(OUT/n) == h, n
    for n, h in read(OUT/'previous_manifest.json')['files'].items(): assert sha(ROOT/n) == h, n
    for task, h in p['data_sha256'].items(): assert sha(ROOT/p['data_root']/Path(*task.split('.', 1))/'test.jsonl') == h, task
    return p


def prepare():
    import torch
    if (OUT/'protocol.json').exists(): verify(); print('Already frozen'); return
    OUT.mkdir(parents=True, exist_ok=True)
    source = read(SOURCE/'protocol.json'); deps = {}; frozen = {}
    assert source['methods'] == BASELINES and source['total_per_method'] == 1200
    assert source['generation'] == dict(input_max_tokens=2048, max_new_tokens=256, do_sample=True,
        temperature=.6, top_p=.9, top_k=50, eos_token_id=128001)
    expected = dict(base=(.3953333333333333, .4922222222222222, .25),
        loraretriever=(.5336666666666667, .5911111111111111, .4475),
        logo_norm=(.5176666666666667, .5744444444444444, .4325),
        logo_entropy=(.5438333333333333, .5880555555555556, .4775),
        jev_choice_mixture=(.5518333333333333, .5997222222222223, .48))
    expected[EQUAL_METHOD] = (.529, .5816666666666667, .45)
    expected[NORM_METHOD] = (.5013333333333333, .5655555555555556, .405)
    for root in [SOURCE, EQUAL, NORM]:
        old = read(root/'protocol.json'); summary = read(root/'summary.json')
        assert summary['complete'] and read(root/'completion_audit.json')['passed']
        assert read(root/'completion_audit.json')['protocol_sha256'] == sha(root/'protocol.json')
        if root != SOURCE: assert read(root/'independent_completion_audit.json')['passed']
        for n, h in old['source_sha256'].items(): assert sha(ROOT/n) == h, n
        for n, h in old['files'].items(): assert sha(root/n) == h, n
        deps.update(old['source_sha256'])
        for n in ['protocol.json', 'summary.json', 'completion_audit.json', 'mixtures.json', 'requests.json', 'mapping.json']:
            frozen[str((root/n).relative_to(ROOT))] = sha(root/n)
        if root != SOURCE: frozen[str((root/'independent_completion_audit.json').relative_to(ROOT))] = sha(root/'independent_completion_audit.json')
        assert (root/'requests.json').read_bytes() == (SOURCE/'requests.json').read_bytes()
        assert (root/'mapping.json').read_bytes() == (SOURCE/'mapping.json').read_bytes()
    for method in COMPARATORS:
        root = location(method); summary = read(root/'summary.json')
        assert np.allclose([summary['totals'][method][k] for k in ['macro', 'same_source', 'bbh']], expected[method], atol=1e-12, rtol=0)
        assert read(root/method/'done.json')['complete']
        frozen[str((root/method/'done.json').relative_to(ROOT))] = sha(root/method/'done.json')
        previous = None
        for task in source['datasets']:
            loc = root/method/task; meta = read(loc/'complete.json')
            assert meta['samples'] == 50 and meta['protocol_sha256'] == sha(root/'protocol.json')
            assert meta['records_sha256'] == sha(loc/'records.jsonl') and meta['end_state_sha256'] == sha(loc/'end_state.pt')
            assert meta['predecessor_end_state_sha256'] == previous; previous = meta['end_state_sha256']
            for n in ['complete.json', 'records.jsonl', 'end_state.pt']: frozen[str((loc/n).relative_to(ROOT))] = sha(loc/n)
    assert read(CHOICE/'independent_audit.json')['passed']
    for rid, h in source['choice_decision_sha256'].items(): assert sha(CHOICE/'requests'/rid/'choice.json') == h, rid
    f = read(FLOOR/'protocol.json'); fs = read(FLOOR/'summary.json')
    assert fs['complete'] and read(FLOOR/'completion_audit.json')['passed']
    for n, h in f['source_sha256'].items(): assert sha(ROOT/n) == h, n
    deps.update(f['source_sha256'])
    for n in ['protocol.json', 'summary.json', 'completion_audit.json', 'selections/beta_0_95.json']:
        deps[str((FLOOR/n).relative_to(ROOT))] = sha(FLOOR/n)
    assert sha(FLOOR/'selections/beta_0_95.json') == fs['selection_sha256']['selections/beta_0_95.json']
    registry = read(PARAM/'adapter_registry.json'); pool = read(ROOT/'reports/logo193_12family_bbh8/pool.json')['experts']
    expert_ids = [r['expert_id'] for r in registry]
    assert expert_ids == [r['expert_id'] for r in pool] and len(expert_ids) == 193
    assert sha(PARAM/'parameter_kernel.npy') == read(PARAM/'kernel_validation.json')['kernel_sha256']
    K = np.load(PARAM/'parameter_kernel.npy'); choices = read(PARAM/'choices.json')
    requests = read(SOURCE/'requests.json'); mapping = read(SOURCE/'mapping.json')
    for req in requests: assert choices[req['request_id']] == read(CHOICE/'requests'/req['request_id']/'choice.json')['probabilities']
    for n in ['requests.json', 'mapping.json']: (OUT/n).write_bytes((SOURCE/n).read_bytes())
    save(OUT/'choices.json', choices); save(OUT/'previous_manifest.json', dict(files=frozen))
    (OUT/'original_partitions.json').write_bytes((NORM/'original_partitions.json').read_bytes())
    offline = read(FLOOR/'selections/beta_0_95.json'); reference_mix = read(EQUAL/'mixtures.json'); mixtures = {}; replay_max_error = 0.
    for req in requests:
        rid = req['request_id']; r = select(choices[rid], K, expert_ids)
        for key in ['indices', 'expert_ids', 'k', 'candidates', 'quality_squared', 'greedy', 'refined', 'logdet', 'rho', 'eta', 'beta', 'quality_floor', 'selected_choice_mass']:
            replay_max_error = max(replay_max_error, assert_floor_replay(r[key], offline[rid][key]))
        assert r['conditional_choice_weights'] == offline[rid]['weights']
        assert r['weights'] == [1/r['k']]*r['k']
        mixtures[rid] = r
    save(OUT/'mixtures.json', mixtures)
    reference_records = {t: rows(EQUAL/EQUAL_METHOD/t/'records.jsonl') for t in source['datasets']}
    plan, boundaries = build_reference_plan(source['datasets'], mapping, reference_records)
    cpu = None; py = None; numpy = None
    for task in source['datasets']:
        state = torch.load(EQUAL/EQUAL_METHOD/task/'end_state.pt', map_location='cpu', weights_only=True)
        assert state['cuda_rng'].tolist() == cuda_state_bytes(0, boundaries[task])
        if cpu is None: cpu, py, numpy = state['cpu_rng'].tolist(), state['python_rng'], state['numpy_rng']
        assert state['cpu_rng'].tolist() == cpu and state['python_rng'] == py and state['numpy_rng'] == numpy
    assert len(plan) == len(mixtures) == 1200
    save(OUT/'reference_rng.json', dict(method=EQUAL_METHOD, source=str(EQUAL.relative_to(ROOT)),
        seed=0, offset_per_generated_token=4, cpu_rng_state=cpu, requests=plan, boundary_offsets=boundaries,
        all_24_source_end_states_verified=True, source_cpu_python_numpy_states_unchanged=True))
    for n in CODE: deps[n] = sha(ROOT/n)
    for n in CODE:
        target = OUT/'code_snapshot'/n; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes((ROOT/n).read_bytes())
    p = dict(source); p.update(scope='User-authorized beta.95 rho16 eta1 equal Mixture full1200; per-request CRN matched to frozen beta1 equal',
        methods=[METHOD], comparison_methods=ALL, rho=16., eta=1., beta=.95,
        quality_formula='q2=16*(.05+.95*p/pmax); original positive Choice support only',
        composition='Native sum_i (1/k) B_i A_i; rank concatenation fusionFalse/native scale1',
        weighting='Equal 1/k, never Choice p or floored DPP quality',
        rng='Per-request CPU/CUDA RNG restored to frozen beta1 equal reference; seed0, CUDA offset reconstructed from actual reference stream and verified at all24 task boundaries',
        crn_reference_method=EQUAL_METHOD, crn_reference_protocol_sha256=sha(EQUAL/'protocol.json'),
        sampling_starts_aligned_only_to=EQUAL_METHOD, historical_other_methods_not_crn_aligned=True,
        formal_generations=1200, baseline_generations_reused=8400, total_generations=1200,
        selected='Dynamic beta.95 DPP subset', selected_per_method={METHOD:'Dynamic beta.95 DPP k'},
        choices_reused=True, api_calls=0, extra_online_base_forwards=0, physical_gpu=1,
        floor_source=str(FLOOR.relative_to(ROOT)), floor_selections_reproduced=1200,
        includes_development_requests=True, original_reserve840_already_evaluated=True,
        source_sha256=deps, files={n: sha(OUT/n) for n in ['requests.json', 'mapping.json', 'choices.json',
            'mixtures.json', 'original_partitions.json', 'previous_manifest.json', 'reference_rng.json']})
    save(OUT/'protocol.json', p)
    ks = [r['k'] for r in mixtures.values()]
    save(OUT/'selection_audit.json', dict(passed=True, requests=1200, rho=16, eta=1, beta=.95,
        offline_selection_matches=1200, equal_weights_verified=True, k_mean=statistics.mean(ks), k_min=min(ks), k_max=max(ks),
        cross_environment_replay_max_absolute_float_error=replay_max_error,
        k_histogram=dict(collections.Counter(ks)), mean_selected_choice_mass=statistics.mean(r['selected_choice_mass'] for r in mixtures.values()),
        same_sets_as_beta1_equal=sum(r['indices'] == reference_mix[rid]['indices'] for rid, r in mixtures.items()),
        local_moves=dict(collections.Counter(move['operation'] for r in mixtures.values() for move in r['refined']['trace'])),
        reference_rng_plan_entries=1200, source_reference_boundaries_verified=24, protocol_sha256=sha(OUT/'protocol.json')))
    print('FROZEN', json.dumps(read(OUT/'selection_audit.json')), flush=True)


def evaluation(out, runtime):
    from run_logo_baselines_v2 import Evaluation
    from jev_replaced20_scoring import SCORER
    class FloorEvaluation(Evaluation):
        def __init__(self):
            super().__init__(out, METHOD, runtime=runtime, scorer=SCORER)
            self.mapping = read(OUT/'mapping.json'); self.mixtures = read(OUT/'mixtures.json')
            self.reference = read(OUT/'reference_rng.json')
            self.cpu_reference = self.torch.tensor(self.reference['cpu_rng_state'], dtype=self.torch.uint8)
        def retrieve(self, dataset, index):
            r = self.mixtures[self.mapping[dataset][index]]
            return r['indices'], r['weights'], []
        def predict(self, row, index):
            stop(); rid = self.mapping[row['_dataset']][index]; ref = self.reference['requests'][rid]
            self.torch.set_rng_state(self.cpu_reference)
            self.torch.cuda.set_rng_state(self.torch.tensor(cuda_state_bytes(ref['seed'], ref['start_offset']), dtype=self.torch.uint8))
            result = super().predict(row, index)
            seed, end_offset = decode_cuda_state(self.torch.cuda.get_rng_state().tolist())
            assert seed == 0 and end_offset == ref['start_offset']+4*result['generated_tokens']
            assert self.torch.equal(self.torch.get_rng_state(), self.cpu_reference)
            result.update(rng_reference_method=EQUAL_METHOD, rng_start_offset=ref['start_offset'], rng_end_offset=end_offset,
                          rng_seed=seed, reference_generated_tokens=ref['reference_generated_tokens'])
            return result
    return FloorEvaluation()


def preflight():
    import torch
    from logo193_bf16_runtime import Runtime193
    from test_jev_semantic_gpu import check_packing
    p = verify(); runtime = Runtime193(); assert runtime.model.generation_config.eos_token_id == 128001
    extreme = max(read(OUT/'mixtures.json').values(), key=lambda r: r['k'])
    packing = check_packing(runtime, extreme['indices'], extreme['weights'])
    runtime.activate([]); runtime.check_activation([], [])
    probe = evaluation(OUT, runtime); probe.reset(); probe.mixtures = read(EQUAL/'mixtures.json'); replayed = []
    for task in ['adversarial_qa.dbert', 'duorc.ParaphraseRC', 'bbh.causal_judgement', 'bbh.word_sorting']:
        data = rows(ROOT/p['data_root']/Path(*task.split('.', 1))/'test.jsonl')
        old = rows(EQUAL/EQUAL_METHOD/task/'records.jsonl')
        for i in [0, 17]:
            r = probe.predict(dict(data[i], _dataset=task), i)
            for key in ['output_tokens', 'prediction', 'score', 'indices', 'weights', 'input_ids_sha256']:
                assert r[key] == old[i][key], (task, i, key)
            replayed.append(dict(task=task, index=i, rng_start_offset=r['rng_start_offset'], tokens_equal=True))
    tasks = ['adversarial_qa.dbert', 'dbpedia_14.dbpedia_14', 'bbh.logical_deduction_three_objects']
    smoke = copy.deepcopy(p); smoke.update(smoke_only=True, datasets=tasks, samples={t: 2 for t in tasks})
    full, resumed = OUT/'preflight/uninterrupted', OUT/'preflight/resumed'
    for path in [full, resumed]: save(path/'protocol.json', smoke)
    engine = evaluation(full, runtime)
    for i, task in enumerate(tasks): assert engine.evaluate(task, i)
    engine = evaluation(resumed, runtime)
    if not (resumed/METHOD/tasks[0]/'complete.json').exists():
        assert not engine.evaluate(tasks[0], 0, stop_after=1)
        with (resumed/METHOD/tasks[0]/'records.jsonl').open('ab') as stream: stream.write(b'UNCOMMITTED_INVALID_TAIL\xff\n')
    torch.rand(7, device='cuda'); torch.rand(7); np.random.rand(7); random.random(); runtime.activate([])
    engine = evaluation(resumed, runtime)
    for i, task in enumerate(tasks):
        assert engine.evaluate(task, i)
        a, b = rows(full/METHOD/task/'records.jsonl'), rows(resumed/METHOD/task/'records.jsonl')
        assert [{k: v for k, v in r.items() if k != 'seconds'} for r in a] == [{k: v for k, v in r.items() if k != 'seconds'} for r in b]
        x = torch.load(full/METHOD/task/'end_state.pt', map_location='cpu', weights_only=True)
        y = torch.load(resumed/METHOD/task/'end_state.pt', map_location='cpu', weights_only=True)
        for key in ['cpu_rng', 'cuda_rng']: assert torch.equal(x[key], y[key])
        for key in ['active', 'numpy_rng', 'python_rng']: assert x[key] == y[key]
    save(OUT/'preflight/passed.json', dict(passed=True, formal_protocol_sha256=sha(OUT/'protocol.json'),
        generations=20, beta1_reference_replays=replayed, beta1_reference_replay_count=8, packing=packing,
        base_isolation=True, uninterrupted_resume_tokens_and_all_rng_equal=True, uncommitted_tail_recovery=True))
    print('PREFLIGHT PASSED', flush=True)


def run():
    from logo193_bf16_runtime import Runtime193
    p = verify(); assert read(OUT/'preflight/passed.json')['passed']
    runtime = Runtime193(); assert runtime.model.generation_config.eos_token_id == 128001
    save(OUT/METHOD/'environment.json', dict(generation_config=runtime.model.generation_config.to_dict(),
        protocol_sha256=sha(OUT/'protocol.json'), physical_gpu=1, rng=p['rng']))
    engine = evaluation(OUT, runtime)
    for position, task in enumerate(p['datasets']): assert engine.evaluate(task, position)
    save(OUT/METHOD/'done.json', dict(complete=True, samples=1200, protocol_sha256=sha(OUT/'protocol.json'), memory=runtime.memory()))
    save(OUT/METHOD/'status.json', dict(status='complete', total_completed=1200, total_expected=1200, updated_unix=time.time()))


def analyze():
    import torch
    from transformers import AutoTokenizer
    from jev_replaced20_scoring import score
    from logo193_topk_audit import validate_topk_with_ties
    p = verify(); assert read(OUT/METHOD/'done.json')['complete']
    tok = AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B', local_files_only=True)
    mapping = read(OUT/'mapping.json'); mixtures = read(OUT/'mixtures.json'); partition = read(OUT/'original_partitions.json')
    reference = read(OUT/'reference_rng.json'); old_equal = read(EQUAL/'mixtures.json')
    ref_records = {t: rows(EQUAL/EQUAL_METHOD/t/'records.jsonl') for t in p['datasets']}
    all_mix = {METHOD: mixtures, EQUAL_METHOD: old_equal, NORM_METHOD: read(NORM/'mixtures.json'), 'jev_choice_mixture': read(SOURCE/'mixtures.json')}
    arrays, units, request_scores = {}, [], []; audited = 0; same_controls = 0
    for method in ALL:
        root = location(method); expected_hash = sha(root/'protocol.json'); previous = None
        active = list(range(193)) if method.startswith('logo_') else []; arrays[method] = []
        for task in p['datasets']:
            directory = root/method/task; meta = read(directory/'complete.json')
            data = rows(ROOT/p['data_root']/Path(*task.split('.', 1))/'test.jsonl'); records = rows(directory/'records.jsonl')
            assert len(data) == len(records) == 50
            assert meta['protocol_sha256'] == expected_hash and meta['input_sha256'] == p['data_sha256'][task]
            assert meta['records_sha256'] == sha(directory/'records.jsonl') and meta['end_state_sha256'] == sha(directory/'end_state.pt')
            assert meta['predecessor_end_state_sha256'] == previous; previous = meta['end_state_sha256']; aliases = []
            for i, (r, gold) in enumerate(zip(records, data)):
                rid = mapping[task][i]; assert r['index'] == i
                assert r['probe_active' if method.startswith('logo_') else 'previous_active'] == active
                assert len(r['indices']) == len(set(r['indices'])) == len(r['weights'])
                assert all(math.isfinite(w) and w >= 0 for w in r['weights'])
                if method == 'base': assert r['indices'] == r['weights'] == []
                elif method in all_mix:
                    m = all_mix[method][rid]; assert r['indices'] == m['indices'] and r['weights'] == m['weights']
                    if method in [METHOD, EQUAL_METHOD]: assert r['weights'] == [1/len(r['indices'])]*len(r['indices'])
                elif method == 'loraretriever': assert len(r['indices']) == 20 and r['weights'] == [.05]*20
                else:
                    cpu = np.argsort(-np.asarray(r['routing_scores']), kind='stable')[:20].tolist()
                    validate_topk_with_ties(r['routing_scores'], r['indices'], r['weights'], cpu)
                text = tok.decode(r['output_tokens'], skip_special_tokens=True).strip(); sc = score(text, gold['completion'], task)
                assert r['prediction'] == sc['scored_text'] and sc['primary'] == r['score']
                ids = np.asarray(tok.encode(gold['context'], truncation=True, max_length=2048), dtype=np.int64)
                assert len(ids) == r['input_tokens'] and hashlib.sha256(ids.tobytes()).hexdigest() == r['input_ids_sha256']
                assert len(r['output_tokens']) == r['generated_tokens'] <= 256
                if method == METHOD:
                    ref = reference['requests'][rid]
                    assert r['rng_reference_method'] == EQUAL_METHOD and r['rng_seed'] == 0
                    assert r['rng_start_offset'] == ref['start_offset']
                    assert r['rng_end_offset'] == ref['start_offset']+4*r['generated_tokens']
                    if r['indices'] == old_equal[rid]['indices']:
                        assert r['output_tokens'] == ref_records[task][i]['output_tokens']; same_controls += 1
                active = r['indices']; aliases.append(sc['all_alias_sensitivity']); audited += 1
                request_scores.append(dict(method=method, task=task, family=p['families'][task], request_id=rid,
                    original_partition=partition[rid], em=float(r['score']), all_alias=float(sc['all_alias_sensitivity']), k=len(r['indices'])))
            state = torch.load(directory/'end_state.pt', map_location='cpu', weights_only=True)
            assert state['active'] == active and state['method'] == method and state['protocol_sha256'] == expected_hash
            if method == METHOD:
                assert state['cuda_rng'].tolist() == cuda_state_bytes(0, records[-1]['rng_end_offset'])
                assert state['cpu_rng'].tolist() == reference['cpu_rng_state']
            assert abs(statistics.mean(r['score'] for r in records)-meta['average']) < 1e-12
            arrays[method].append([r['score'] for r in records])
            units.append(dict(method=method, task=task, family=p['families'][task], n=50,
                em=statistics.mean(r['score'] for r in records), all_alias_em=statistics.mean(aliases), seconds=sum(r['seconds'] for r in records)))
        arrays[method] = np.asarray(arrays[method], dtype=float)
    assert audited == 9600 and same_controls == read(OUT/'selection_audit.json')['same_sets_as_beta1_equal']
    totals = {m: aggregate(a, p) for m, a in arrays.items()}
    for method in COMPARATORS:
        old = read(location(method)/'summary.json')['totals'][method]
        for key in ['macro', 'same_source', 'bbh']: assert abs(totals[method][key]-old[key]) < 1e-12
    comparisons = {m: dict(bootstrap_delta(arrays[METHOD]-arrays[m], p), matched_starting_rng=(m == EQUAL_METHOD)) for m in COMPARATORS}
    groups = {}
    for name, n in [('development', 10), ('holdout', 5), ('reserve', 35)]:
        positions = {t: [i for i, rid in enumerate(mapping[t]) if partition[rid] == name] for t in p['datasets']}
        assert all(len(v) == n for v in positions.values())
        groups[name] = dict(requests=24*n, totals={m: aggregate(a, p, positions) for m, a in arrays.items()},
            comparisons={m: bootstrap_delta(arrays[METHOD]-arrays[m], p, positions=positions) for m in COMPARATORS})
    verify(); dest = OUT/'comparison'; dest.mkdir(exist_ok=True)
    summary = dict(complete=True, audit_passed=True, requests=1200, methods=ALL, totals=totals,
        new_formal_generations=1200, baseline_generations_reused=8400, dpp_comparisons=comparisons,
        original_partition_results=groups, k=read(OUT/'selection_audit.json'), beta=.95, rho=16, eta=1,
        rng=p['rng'], crn_reference_method=EQUAL_METHOD, rng_starts_validated=1200,
        same_set_controls_identical_tokens=same_controls, historical_other_methods_not_crn_aligned=True,
        single_seed=True, includes_development_requests=True, original_reserve840_already_evaluated=True,
        api_calls=0, extra_online_base_forwards=0, protocol_sha256=sha(OUT/'protocol.json'))
    csvsave(dest/'request_scores.csv', request_scores); csvsave(dest/'unit_scores.csv', units)
    csvsave(dest/'family_scores.csv', [dict(family=f, **{m: totals[m]['families'][f] for m in ALL}) for f in sorted(totals[METHOD]['families'])])
    save(OUT/'summary.json', summary); report(summary); plot(summary)
    save(OUT/'completion_audit.json', dict(passed=True, records_audited=9600, new_formal_generations=1200,
        baseline_records_redecoded_rescored=8400, all_inputs_activation_weights_checkpoint_chains=True,
        rng_start_reference_matches=1200, same_set_control_token_matches=same_controls,
        unchanged_choice_and_previous_outputs=True, old_seven_method_scores_reproduced=True, protocol_sha256=sha(OUT/'protocol.json')))
    print('COMPLETE', json.dumps(totals), flush=True)


def report(s):
    dest = OUT/'comparison'; table = ['|方法|全部20家族|同源12家族|BBH8|', '|---|---:|---:|---:|']
    for method, label in zip(ALL, PRETTY):
        v = s['totals'][method]; table.append(f"|{label}|{v['macro']:.2%}|{v['same_source']:.2%}|{v['bbh']:.2%}|")
    (dest/'result_table.md').write_text('\n'.join(table)+'\n')
    lines = ['# beta0.95质量下限DPP＋等权Mixture：1200请求', '',
        '同1200请求/20家族/24子集/193池。rho16 eta1 beta.95，原Route B精确Kernel和Choice，greedy+strict local，1/k原生sumBA、fusionFalse、scale1。BF16、2048/256、.6/.9/50、EOS128001，原首行EM/QA首参考。', '',
        '**本轮每条请求的CPU/CUDA采样起点对齐历史beta1等权DPP。旧参考流24个边界和8条真实token重放验证通过。beta.95 vs beta1等权是共同随机数配对；其他旧方法仍是其历史连续流，表中成绩冻结复用，采样起点不逐条对齐。**', '',
        '新生成1200，旧8400记录复用且全部重新解码/评分/输入/权重/状态链审核。选集逐条复现beta.95离线版本。', '']+table
    lines += ['', '|新方法相对方法|全20宏EM差pp|95%配对区间pp|胜/平/负|起始RNG配对|', '|---|---:|---|---|---|']
    for method, c in s['dpp_comparisons'].items():
        lines.append(f"|{method}|{100*c['delta']:+.2f}|[{100*c['ci95'][0]:+.2f},{100*c['ci95'][1]:+.2f}]|{c['wins']}/{c['ties']}/{c['losses']}|{'是' if c['matched_starting_rng'] else '否，历史对照'}|")
    lines += ['', f"平均k={s['k']['k_mean']:.4f}，范围{s['k']['k_min']}–{s['k']['k_max']}。相同选集控制{s['same_set_controls_identical_tokens']}条，输出tokens均与旧beta1等权一致。", '',
        '## 原划分的补充结果', '', '全1200含240开发/120旧pilot/840原reserve，840已在前轮使用，不是新的未见确认；全样本和任务存在历史开发偏差。以下分组仅补充，不与55046条跨轮总览或旧逐请求seed实验混用。']
    for name, group in s['original_partition_results'].items():
        lines += ['', f"### {name}：{group['requests']}请求", '', '|方法|20家族宏EM|同源12|BBH8|', '|---|---:|---:|---:|']
        for method, label in zip(ALL, PRETTY):
            v = group['totals'][method]; lines.append(f"|{label}|{v['macro']:.2%}|{v['same_source']:.2%}|{v['bbh']:.2%}|")
    lines += ['', '按请求配对、任务内bootstrap2000 seed20261103；单seed，七项比较未多重校正，不当跨seed稳定性/非劣保证。共同随机数用于控制采样起点，并不单独识别具体成员、数量与等权系数变化的贡献。QA全别名敏感性见unit_scores.csv。', '',
        '指标：子集均值→家族内子集等权→20家族等权宏；普通12与BBH8各自宏。0新API、0在线BaseProbe，全部原结果保持不变。']
    (dest/'report.md').write_text('\n'.join(lines)+'\n')


def plot(s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest = OUT/'comparison'
    cells = [[label]+[f"{100*s['totals'][method][key]:.2f}" for key in ['macro', 'same_source', 'bbh']] for method, label in zip(ALL, PRETTY)]
    fig, ax = plt.subplots(figsize=(12.5, 4.8)); ax.axis('off')
    tab = ax.table(cellText=cells, colLabels=['Method', 'Macro20 EM%', 'Source12', 'BBH8'], cellLoc='center', loc='center', colWidths=[.49, .17, .17, .17])
    tab.auto_set_font_size(False); tab.set_fontsize(10); tab.scale(1, 1.8)
    for col in range(4): tab[(8, col)].set_facecolor('#f7dfbf')
    for ext in ['png', 'pdf']: fig.savefig(dest/('result_table.'+ext), dpi=200, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    hist = s['k']['k_histogram']; x = sorted(int(k) for k in hist)
    axes[0].bar(x, [hist[str(k)] for k in x], color='#397f96'); axes[0].set(title='beta0.95 selected cardinality', xlabel='k', ylabel='Requests')
    for i, method in enumerate(COMPARATORS):
        c = s['dpp_comparisons'][method]; color = '#c97832' if method == EQUAL_METHOD else '#397f96'
        axes[1].plot(np.array(c['ci95'])*100, [i, i], color=color); axes[1].scatter(100*c['delta'], i, color=color)
    axes[1].set_yticks(range(7), PRETTY[:7]); axes[1].invert_yaxis(); axes[1].axvline(0, color='black', linestyle='--')
    axes[1].set(title='Paired differences; orange = matched RNG reference', xlabel='Macro EM difference (pp)'); axes[1].margins(x=.1, y=.12)
    for ext in ['png', 'pdf']: fig.savefig(dest/('dpp_diagnostics.'+ext), dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['prepare', 'preflight', 'run', 'analyze']); args = ap.parse_args(); globals()[args.stage]()
