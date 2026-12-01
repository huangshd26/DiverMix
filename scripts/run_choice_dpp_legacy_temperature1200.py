"""Frozen DPP and raw legacy responsibility scores; only temperature-softmax mapping changes."""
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
from choice_dpp_score_softmax import coefficients
from choice_dpp_reference_rng import build_reference_plan, cuda_state_bytes, decode_cuda_state
from run_choice_dpp_r16_prob1200 import read, sha, rows, save, csvsave, aggregate, bootstrap_delta

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'reports/jev_choice_mixture1200'
EQUAL = ROOT/'reports/choice_dpp_r16_equal1200'
NORM = ROOT/'reports/choice_dpp_r16_prob1200'
FLOOR = ROOT/'reports/parameter_dpp_quality_floor_v1'
PARAM = ROOT/'reports/parameter_dpp_v1'
CHOICE = ROOT/'reports/jev_choice_replaced20_v2_openrouter1200'
UNITNORM = ROOT/'reports/choice_dpp_b095_equal_unitnorm1200_crn'
FIT = ROOT/'reports/choice_dpp_b095_fit_score1200_gpu0_crn'
UNITNORM_METHOD = 'jev_choice_dpp_r16_e1_b095_equal_unitnorm_crn'
FIT_METHOD = 'jev_choice_dpp_r16_e1_b095_fit_score_crn'
B095 = ROOT/'reports/choice_dpp_b095_equal1200_crn'
SCORE = ROOT/'reports/choice_dpp_b095_score1200_gpu1_crn'
B095_METHOD = 'jev_choice_dpp_r16_e1_b095_equal_crn'
SCORE_METHOD = 'jev_choice_dpp_r16_e1_b095_score_crn'
EQUAL_METHOD = 'jev_choice_dpp_r16_e1_equal'
NORM_METHOD = 'jev_choice_dpp_r16_e1_prob'
LEGACY_T1 = ROOT/'reports/choice_dpp_b095_score_softmax1200_crn'
LEGACY_T1_METHOD = 'jev_choice_dpp_r16_e1_b095_legacy_score_softmax_crn'
FIT_SOFT = ROOT/'reports/choice_dpp_b095_fit_score_softmax1200_crn'
FIT_SOFT_METHOD = 'jev_choice_dpp_r16_e1_b095_fit_score_softmax_crn'
ARMS = {'t15': (1.5, 'choice_dpp_b095_legacy_score_t15_1200_crn', 'jev_choice_dpp_r16_e1_b095_legacy_score_t15_crn'),
        't20': (2.0, 'choice_dpp_b095_legacy_score_t20_1200_crn', 'jev_choice_dpp_r16_e1_b095_legacy_score_t20_crn')}
ARM = None
OUT = None
METHOD = None

BASELINES = ['base', 'loraretriever', 'logo_norm', 'logo_entropy', 'jev_choice_mixture']
COMPARATORS = BASELINES+[EQUAL_METHOD, NORM_METHOD, B095_METHOD, SCORE_METHOD, UNITNORM_METHOD, FIT_METHOD, LEGACY_T1_METHOD, FIT_SOFT_METHOD]
ALL = COMPARATORS+[METHOD]
PRETTY = ['Base', 'LoRARetriever', 'LoGo Norm', 'LoGo Entropy', 'Choice probability Mixture',
          'DPP beta1 equal', 'DPP beta1 Choice-prob', 'DPP beta0.95 equal',
          'DPP beta0.95 legacy responsibility Score', 'DPP beta0.95 equal / expert norm',
          'DPP beta0.95 task/output-fit Score', 'DPP legacy Score softmax T=1',
          'DPP task/output-fit Score softmax T=1', 'DPP legacy Score softmax']
CODE = ['scripts/run_choice_dpp_legacy_temperature1200.py',
    'scripts/continue_choice_dpp_legacy_temperature1200.py',
    'scripts/audit_choice_dpp_legacy_temperature1200.py',
    'scripts/choice_dpp_score_softmax.py', 'tests/test_choice_dpp_score_softmax.py',
    'configs/jev_dpp_legacy_temperature_ablation.json', 'scripts/choice_dpp_reference_rng.py',
    'scripts/run_choice_dpp_r16_prob1200.py', 'scripts/run_logo_baselines_v2.py',
    'scripts/logo193_bf16_runtime.py', 'scripts/logo_bf16_runtime.py',
    'scripts/test_jev_semantic_gpu.py', 'scripts/jev_replaced20_scoring.py',
    'scripts/logo193_scoring.py', 'scripts/logo_author_eval_protocol.py',
    'scripts/logo193_topk_audit.py', 'scripts/jev_dpp_score_composition.py',
    'scripts/jev_dpp_score_router.py', 'scripts/jev_semantic_router.py',
    'tests/test_legacy_temperature_arms.py']


def configure(arm):
    global ARM, OUT, METHOD, ALL
    if arm not in ARMS: raise ValueError('Expected fixed t15 or t20 arm')
    ARM = arm
    t, name, METHOD = ARMS[arm]
    OUT = ROOT/'reports'/name
    ALL = COMPARATORS+[METHOD]
    return t


def location(method):
    return {METHOD: OUT, B095_METHOD: B095, SCORE_METHOD: SCORE, FIT_METHOD: FIT,
            UNITNORM_METHOD: UNITNORM, LEGACY_T1_METHOD: LEGACY_T1, FIT_SOFT_METHOD: FIT_SOFT, EQUAL_METHOD: EQUAL, NORM_METHOD: NORM}.get(method, SOURCE)


def stop():
    if (OUT/'stop_requested.json').exists(): raise RuntimeError('Own experiment stop requested')


def verify():
    stop(); p = read(OUT/'protocol.json')
    for n, h in p['source_sha256'].items(): assert sha(ROOT/n) == h, n
    for n, h in p['files'].items(): assert sha(OUT/n) == h, n
    for n, h in read(OUT/'previous_manifest.json')['files'].items(): assert sha(ROOT/n) == h, n
    for task, h in p['data_sha256'].items(): assert sha(ROOT/p['data_root']/Path(*task.split('.', 1))/'test.jsonl') == h, task
    return p


def prepare(gpu=0, temperature=None):
    if (OUT/'protocol.json').exists(): verify(); print('Already frozen'); return
    from jev_dpp_score_composition import decision_weights
    config = read(ROOT/'configs/jev_dpp_legacy_temperature_ablation.json')
    t = config['arms'][ARM]['weight_temperature']
    assert temperature is None or temperature == t
    assert t == ARMS[ARM][0]
    coefficients(['check'], {'check': 1.}, t)
    assert gpu in [0, 1, 2] and not isinstance(gpu, bool)
    OUT.mkdir(parents=True, exist_ok=True)
    source = read(SOURCE/'protocol.json'); deps = {}; frozen = {}
    assert source['generation'] == dict(input_max_tokens=2048, max_new_tokens=256,
        do_sample=True, temperature=.6, top_p=.9, top_k=50, eos_token_id=128001)
    for directory in [SOURCE, EQUAL, NORM, B095, SCORE, UNITNORM, FIT, LEGACY_T1, FIT_SOFT]:
        old = read(directory/'protocol.json')
        assert read(directory/'summary.json')['complete'] and read(directory/'completion_audit.json')['passed']
        if directory != SOURCE: assert read(directory/'independent_completion_audit.json')['passed']
        for name, value in old['source_sha256'].items():
            assert sha(ROOT/name) == value, name; deps[name] = value
        for name, value in old['files'].items(): assert sha(directory/name) == value, name
        for name in ['protocol.json', 'summary.json', 'completion_audit.json', 'mixtures.json', 'requests.json', 'mapping.json']:
            frozen[str((directory/name).relative_to(ROOT))] = sha(directory/name)
        if directory != SOURCE:
            frozen[str((directory/'independent_completion_audit.json').relative_to(ROOT))] = sha(directory/'independent_completion_audit.json')
        assert (directory/'requests.json').read_bytes() == (SOURCE/'requests.json').read_bytes()
        assert (directory/'mapping.json').read_bytes() == (SOURCE/'mapping.json').read_bytes()
    for method in COMPARATORS:
        directory = location(method); previous = None
        assert read(directory/method/'done.json')['complete']
        frozen[str((directory/method/'done.json').relative_to(ROOT))] = sha(directory/method/'done.json')
        for task in source['datasets']:
            path = directory/method/task; meta = read(path/'complete.json')
            assert meta['samples'] == 50 and meta['protocol_sha256'] == sha(directory/'protocol.json')
            assert meta['records_sha256'] == sha(path/'records.jsonl') and meta['end_state_sha256'] == sha(path/'end_state.pt')
            assert meta['predecessor_end_state_sha256'] == previous; previous = meta['end_state_sha256']
            for name in ['complete.json', 'records.jsonl', 'end_state.pt']:
                frozen[str((path/name).relative_to(ROOT))] = sha(path/name)
    for name in ['requests.json', 'mapping.json', 'choices.json', 'original_partitions.json', 'reference_rng.json']:
        (OUT/name).write_bytes((B095/name).read_bytes())
    assert (OUT/'reference_rng.json').read_bytes() == (SCORE/'reference_rng.json').read_bytes() == (FIT/'reference_rng.json').read_bytes() == (LEGACY_T1/'reference_rng.json').read_bytes() == (FIT_SOFT/'reference_rng.json').read_bytes()
    old_protocol = read(SCORE/'protocol.json'); metadata = read(SCORE/'pool_metadata.json')
    assert read(SCORE/'independent_routing_audit.json')['passed']
    for name in ['routing_import.json', 'routing_manifest.json', 'routing_audit.json', 'api_environment.json', 'cards.json', 'pool_metadata.json', 'selections.json', 'reference_rng.json']:
        frozen[str((SCORE/name).relative_to(ROOT))] = sha(SCORE/name)
    # Pin all original successful/attempt records and their imported copies.
    original = ROOT/old_protocol['score_routing_root']
    for name, value in read(SCORE/'routing_import.json')['files'].items():
        path = ROOT/name; rel = path.relative_to(original)
        assert sha(path) == value == sha(SCORE/rel)
        frozen[name] = value; frozen[str((SCORE/rel).relative_to(ROOT))] = value
    registry = read(PARAM/'adapter_registry.json'); ids = [r['expert_id'] for r in registry]
    assert len(ids) == 193 and ids == [r['expert_id'] for r in read(ROOT/'reports/logo193_12family_bbh8/pool.json')['experts']]
    for name in ['parameter_kernel.npy', 'adapter_registry.json', 'kernel_validation.json']:
        deps[str((PARAM/name).relative_to(ROOT))] = sha(PARAM/name)
    previous_mix = read(SCORE/'mixtures.json'); equal = read(B095/'mixtures.json')
    reference_t1 = read(LEGACY_T1/'mixtures.json')
    fit = read(FIT/'mixtures.json'); mapping = read(OUT/'mapping.json'); by_rid = {rid: (task, i) for task, rr in mapping.items() for i, rid in enumerate(rr)}
    mixtures = {}; features = []
    for rid, old in previous_mix.items():
        decision_path = SCORE/'decisions'/(rid+'.json'); d = read(decision_path)
        ix, linear = decision_weights(d, metadata)
        assert ix == old['indices'] == equal[rid]['indices'] == fit[rid]['indices']
        assert old['scores'] == d['scores'] and linear == old['weights']
        assert old['scores'] == reference_t1[rid]['scores'] and ix == reference_t1[rid]['indices']
        assert sha(decision_path) == old['decision_sha256']
        selected = old['expert_ids']; k = old['k']
        assert selected == [ids[i] for i in ix] and k == len(selected)
        value = copy.deepcopy(old); value['source_score_decision_sha256'] = value.pop('decision_sha256')
        value['weights'] = coefficients(selected, old['scores'], t)
        value['nonzero_weight_k'] = sum(w > 0 for w in value['weights'])
        value['weight_fallback_reason'] = None
        value['weighting'] = 'softmax of original raw responsibility Score / T; no blending, no parameter-norm scaling'
        value['weight_temperature'] = float(t)
        w = value['weights']; u = [1/k]*k
        features.append(dict(request_id=rid, task=by_rid[rid][0], index=by_rid[rid][1], k=k,
            weight_temperature=float(t), old_max_weight=max(linear), new_max_weight=max(w),
            old_effective_count=1/math.fsum(x*x for x in linear), new_effective_count=1/math.fsum(x*x for x in w),
            old_distance_to_equal=math.fsum(abs(x-1/k) for x in linear), new_distance_to_equal=math.fsum(abs(x-1/k) for x in w),
            mapping_change_l1=math.fsum(abs(a-b) for a,b in zip(w,linear)),
            identical_to_legacy=w==linear, identical_to_equal=w==u))
        mixtures[rid] = value
    assert len(mixtures) == len(by_rid) == 1200
    save(OUT/'mixtures.json', mixtures); save(OUT/'previous_manifest.json', dict(files=frozen))
    csvsave(OUT/'offline_weight_features.csv', features)
    for name in CODE:
        deps[name] = sha(ROOT/name); target = OUT/'code_snapshot'/name
        target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes((ROOT/name).read_bytes())
    files = ['requests.json', 'mapping.json', 'choices.json', 'original_partitions.json', 'reference_rng.json',
             'mixtures.json', 'previous_manifest.json', 'offline_weight_features.csv']
    p = dict(source)
    p.update(version='choice-dpp-b095-legacy-temperature1200-v1', temperature_arm=ARM, fixed_temperature_plan=[1.5,2.0],
        scope='User-authorized full1200: old conditional-unique-responsibility Score; only score-to-weight mapping changed',
        methods=[METHOD], comparison_methods=ALL, physical_gpu=gpu, rho=16., eta=1., beta=.95,
        quality_formula='q2=16*(.05+.95*p/pmax); same positive Choice support and cached DPP members',
        composition='Native sum_i softmax(raw_s/T)_i B_i A_i; fusion=False; native alpha/r1',
        weighting='exp((s_i-max(s))/T)/fsum(exp((s_j-max(s))/T)); original raw SDK Score',
        weight_temperature=float(t), uniform_blending=False, parameter_norm_scaling=False,
        score_source=str(SCORE.relative_to(ROOT)), score_source_protocol_sha256=sha(SCORE/'protocol.json'),
        original_score_namespace_sha256=old_protocol['score_source_protocol_sha256'],
        score_rubric='original conditional unique responsibility 0..4; unchanged cached scores',
        score_criteria=old_protocol['score_criteria'], generation_temperature=.6,
        rng=read(B095/'protocol.json')['rng'], crn_reference_method=EQUAL_METHOD,
        sampling_starts_aligned_to=[EQUAL_METHOD, B095_METHOD, SCORE_METHOD, UNITNORM_METHOD, FIT_METHOD, LEGACY_T1_METHOD, FIT_SOFT_METHOD],
        historical_other_methods_not_crn_aligned=True, primary_comparison=LEGACY_T1_METHOD,
        formal_generations=1200, total_generations=1200, baseline_generations_reused=15600,
        selected_per_method={METHOD:'Same beta.95 DPP membership and k as legacy Score/equal'},
        choices_reused=True, score_api_calls=0, api_calls=0, extra_online_base_forwards=0,
        includes_development_requests=True, original_reserve840_already_evaluated=True,
        source_sha256=deps, files={name:sha(OUT/name) for name in files})
    save(OUT/'protocol.json', p)
    save(OUT/'selection_audit.json', dict(passed=True, requests=1200, same_sets_and_raw_scores_as_legacy=1200,
        rho=16., eta=1., beta=.95, k_mean=statistics.mean(m['k'] for m in mixtures.values()),
        k_min=min(m['k'] for m in mixtures.values()), k_max=max(m['k'] for m in mixtures.values()),
        weight_temperature=float(t), source_raw_scores_unchanged=True, api_calls=0,
        identical_coefficients_vs_legacy=sum(f['identical_to_legacy'] for f in features),
        identical_coefficients_vs_equal=sum(f['identical_to_equal'] for f in features),
        mean_max_weight=statistics.mean(f['new_max_weight'] for f in features),
        mean_effective_count=statistics.mean(f['new_effective_count'] for f in features),
        mean_distance_to_equal=statistics.mean(f['new_distance_to_equal'] for f in features),
        protocol_sha256=sha(OUT/'protocol.json')))
    verify(); print('FROZEN', sha(OUT/'protocol.json'), read(OUT/'selection_audit.json'), flush=True)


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
    concentrated = max(read(OUT/'mixtures.json').values(), key=lambda m: max(m['weights']))
    packing = [check_packing(runtime, m['indices'], m['weights']) for m in [extreme, concentrated]]
    runtime.activate([]); runtime.check_activation([], [])
    probe = evaluation(OUT, runtime); probe.reset(); probe.mixtures = read(LEGACY_T1/'mixtures.json'); replayed = []
    for task in ['adversarial_qa.dbert', 'duorc.ParaphraseRC', 'bbh.causal_judgement', 'bbh.word_sorting']:
        data = rows(ROOT/p['data_root']/Path(*task.split('.', 1))/'test.jsonl')
        old = rows(LEGACY_T1/LEGACY_T1_METHOD/task/'records.jsonl')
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
        generations=20, legacy_T1_reference_replays=replayed, legacy_T1_reference_replay_count=8, packing=packing,
        base_isolation=True, uninterrupted_resume_tokens_and_all_rng_equal=True, uncommitted_tail_recovery=True))
    print('PREFLIGHT PASSED', flush=True)


def run():
    from logo193_bf16_runtime import Runtime193
    p = verify(); assert read(OUT/'preflight/passed.json')['passed']
    runtime = Runtime193(); assert runtime.model.generation_config.eos_token_id == 128001
    save(OUT/METHOD/'environment.json', dict(generation_config=runtime.model.generation_config.to_dict(),
        protocol_sha256=sha(OUT/'protocol.json'), physical_gpu=p['physical_gpu'], rng=p['rng']))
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
    reference = read(OUT/'reference_rng.json'); old_equal = read(B095/'mixtures.json')
    ref_records = {t: rows(B095/B095_METHOD/t/'records.jsonl') for t in p['datasets']}
    all_mix = {METHOD: mixtures, EQUAL_METHOD: read(EQUAL/'mixtures.json'), NORM_METHOD: read(NORM/'mixtures.json'), 'jev_choice_mixture': read(SOURCE/'mixtures.json'),
               B095_METHOD: read(B095/'mixtures.json'), SCORE_METHOD: read(SCORE/'mixtures.json'),
               UNITNORM_METHOD: read(UNITNORM/'mixtures.json'), FIT_METHOD: read(FIT/'mixtures.json'),
               LEGACY_T1_METHOD: read(LEGACY_T1/'mixtures.json'), FIT_SOFT_METHOD: read(FIT_SOFT/'mixtures.json')}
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
                    if method in [EQUAL_METHOD, B095_METHOD]: assert r['weights'] == [1/len(r['indices'])]*len(r['indices'])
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
                    if r['indices'] == old_equal[rid]['indices'] and r['weights'] == old_equal[rid]['weights']:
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
    assert audited == 16800 and same_controls == read(OUT/'selection_audit.json')['identical_coefficients_vs_equal']
    totals = {m: aggregate(a, p) for m, a in arrays.items()}
    for method in COMPARATORS:
        old = read(location(method)/'summary.json')['totals'][method]
        for key in ['macro', 'same_source', 'bbh']: assert abs(totals[method][key]-old[key]) < 1e-12
    comparisons = {m: dict(bootstrap_delta(arrays[METHOD]-arrays[m], p), matched_starting_rng=m in [EQUAL_METHOD, B095_METHOD, SCORE_METHOD, UNITNORM_METHOD, FIT_METHOD, LEGACY_T1_METHOD, FIT_SOFT_METHOD], same_dpp_selection=m in [B095_METHOD, SCORE_METHOD, UNITNORM_METHOD, FIT_METHOD, LEGACY_T1_METHOD, FIT_SOFT_METHOD]) for m in COMPARATORS}
    groups = {}
    for name, n in [('development', 10), ('holdout', 5), ('reserve', 35)]:
        positions = {t: [i for i, rid in enumerate(mapping[t]) if partition[rid] == name] for t in p['datasets']}
        assert all(len(v) == n for v in positions.values())
        groups[name] = dict(requests=24*n, totals={m: aggregate(a, p, positions) for m, a in arrays.items()},
            comparisons={m: bootstrap_delta(arrays[METHOD]-arrays[m], p, positions=positions) for m in COMPARATORS})
    verify(); dest = OUT/'comparison'; dest.mkdir(exist_ok=True)
    summary = dict(complete=True, audit_passed=True, requests=1200, methods=ALL, totals=totals,
        new_formal_generations=1200, baseline_generations_reused=15600, comparisons=comparisons,
        original_partition_results=groups, k=read(OUT/'selection_audit.json'), weight_temperature=p['weight_temperature'], physical_gpu=p['physical_gpu'], beta=.95, rho=16, eta=1,
        rng=p['rng'], crn_reference_method=EQUAL_METHOD, rng_starts_validated=1200,
        same_set_controls_identical_tokens=same_controls, historical_other_methods_not_crn_aligned=True,
        single_seed=True, includes_development_requests=True, original_reserve840_already_evaluated=True,
        api_calls=0, extra_online_base_forwards=0, protocol_sha256=sha(OUT/'protocol.json'))
    csvsave(dest/'request_scores.csv', request_scores); csvsave(dest/'unit_scores.csv', units)
    csvsave(dest/'family_scores.csv', [dict(family=f, **{m: totals[m]['families'][f] for m in ALL}) for f in sorted(totals[METHOD]['families'])])
    save(OUT/'summary.json', summary); report(summary); plot(summary)
    save(OUT/'completion_audit.json', dict(passed=True, records_audited=16800, new_formal_generations=1200,
        baseline_records_redecoded_rescored=15600, all_inputs_activation_weights_checkpoint_chains=True,
        rng_start_reference_matches=1200, same_set_control_token_matches=same_controls,
        unchanged_choice_and_previous_outputs=True, old_thirteen_method_scores_reproduced=True, protocol_sha256=sha(OUT/'protocol.json')))
    print('COMPLETE', json.dumps(totals), flush=True)


def display_labels(s):
    return PRETTY[:-1]+[PRETTY[-1]+f" (T={s['weight_temperature']:g})"]


def report(s):
    dest = OUT/'comparison'; labels = display_labels(s)
    table = ['|方法|全部20家族宏EM|同源12家族|BBH8|', '|---|---:|---:|---:|']
    for method, label in zip(ALL, labels):
        v=s['totals'][method];table.append(f"|{label}|{v['macro']:.2%}|{v['same_source']:.2%}|{v['bbh']:.2%}|")
    (dest/'result_table.md').write_text('\n'.join(table)+'\n')
    lines = ['# 旧独特职责Score：只改变为温度softmax映射', '',
        f"同1200请求、20家族、24子集、193池；rho16 eta1 beta.95，权重映射温度T={s['weight_temperature']:g}，实际GPU{s['physical_gpu']}。",
        '原始旧独特职责Score逐值复用，不使用新任务/输出适配Score。w_i=exp((s_i-max(s))/T)/sum_j exp((s_j-max(s))/T)。减max仅数值稳定；没有先归一化Score、等权插值、confidence乘权或专家范数缩放。',
        'Choice/DPP成员/k、原BF16原生sum(w BA)、输入2048/输出256、生成temperature .6/top_p .9/top_k50/EOS128001、原首行EM/QA首参考保持。0新API。',
        '每请求CPU/CUDA起点与旧职责Score、beta.95等权、适配Score、旧beta1等权与范数消融对齐；其他旧方法为其历史采样流。旧15600记录冻结复用且全部重解码评分，新生成1200。', '']+table
    lines += ['', '|相对方法|宏EM差pp|95%配对区间pp|胜/平/负|起始RNG配对|', '|---|---:|---|---|---|']
    for method,c in s['comparisons'].items():
        lines.append(f"|{method}|{100*c['delta']:+.2f}|[{100*c['ci95'][0]:+.2f},{100*c['ci95'][1]:+.2f}]|{c['wins']}/{c['ties']}/{c['losses']}|{c['matched_starting_rng']}|")
    lines += ['', f"1200选集与原始Score不变；平均k={s['k']['k_mean']:.6f}（{s['k']['k_min']}–{s['k']['k_max']}）。", '',
        '单seed，同批历史已用请求，含240开发/120旧pilot/840已用reserve；不是新独立保留集确认。任务内配对bootstrap2000次、seed20261103，十三项比较未多重校正。没有按本轮精度调T或rubric。']
    for name,g in s['original_partition_results'].items():
        lines += ['',f"## 原划分{name}（{g['requests']}条，历史已使用）",'', '|方法|宏20|同源12|BBH8|','|---|---:|---:|---:|']
        for method,label in zip(ALL,labels):
            v=g['totals'][method];lines.append(f"|{label}|{v['macro']:.2%}|{v['same_source']:.2%}|{v['bbh']:.2%}|")
    (dest/'report.md').write_text('\n'.join(lines)+'\n')


def plot(s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cells=[[label]+[f"{100*s['totals'][m][key]:.2f}" for key in ['macro','same_source','bbh']] for m,label in zip(ALL,display_labels(s))]
    fig,ax=plt.subplots(figsize=(14,7));ax.axis('off')
    tab=ax.table(cellText=cells,colLabels=['Method','Macro20 EM%','Source12','BBH8'],cellLoc='center',loc='center',colWidths=[.52,.16,.16,.16])
    tab.auto_set_font_size(False);tab.set_fontsize(10);tab.scale(1,1.9)
    for j in range(4):tab[(len(ALL),j)].set_facecolor('#f7dfbf')
    for ext in ['png','pdf']:fig.savefig(OUT/'comparison'/('result_table.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','preflight','run','analyze']);ap.add_argument('--gpu',type=int,choices=[0,1,2],default=0);ap.add_argument('--arm',choices=['t15','t20'],required=True)
    args=ap.parse_args(); configure(args.arm)
    if args.stage=='prepare':prepare(args.gpu)
    else:globals()[args.stage]()
