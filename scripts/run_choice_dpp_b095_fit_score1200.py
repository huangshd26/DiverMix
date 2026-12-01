"""GPU1: cached Choice -> frozen floor-DPP -> real conditional Score -> Mixture.

Prepare and adapt are offline. api-smoke/score need a credential in memory;
preflight/run use only audited saved weights. All historical experiments stay
read-only. New generations share the beta.95 equal reference's request RNG.
"""
import argparse
import collections
import concurrent.futures
import copy
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import statistics
import threading
import time

import numpy as np

from jev_dpp_fit_score_router import FitScoreRouter as DPPScoreRouter, score_weights, RUBRIC_ID, VERSION
from jev_dpp_fit_score_router import decision_weights
from jev_semantic_router import digest, COMMON_RULES_EN
from jev_dpp_fit_score_router import RUBRIC_EN, SCORE_EN
from run_jev_dpp_score import load_inputs
from run_choice_dpp_r16_prob1200 import read, sha, save, rows, csvsave, aggregate, bootstrap_delta
from choice_dpp_reference_rng import cuda_state_bytes, decode_cuda_state

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/choice_dpp_b095_fit_score1200_crn'
OLD_SCORE = ROOT/'reports/choice_dpp_b095_score1200_gpu1_crn'
UNITNORM = ROOT/'reports/choice_dpp_b095_equal_unitnorm1200_crn'
OLD_SCORE_METHOD = 'jev_choice_dpp_r16_e1_b095_score_crn'
UNITNORM_METHOD = 'jev_choice_dpp_r16_e1_b095_equal_unitnorm_crn'
EQUAL = ROOT/'reports/choice_dpp_b095_equal1200_crn'
SOURCE = ROOT/'reports/jev_choice_mixture1200'
OLD_EQUAL = ROOT/'reports/choice_dpp_r16_equal1200'
OLD_PROB = ROOT/'reports/choice_dpp_r16_prob1200'
METHOD = 'jev_choice_dpp_r16_e1_b095_fit_score_crn'
EQUAL_METHOD = 'jev_choice_dpp_r16_e1_b095_equal_crn'
OLD_EQUAL_METHOD = 'jev_choice_dpp_r16_e1_equal'
OLD_PROB_METHOD = 'jev_choice_dpp_r16_e1_prob'
BASELINES = ['base', 'loraretriever', 'logo_norm', 'logo_entropy', 'jev_choice_mixture']
COMPARATORS = BASELINES+[OLD_EQUAL_METHOD, OLD_PROB_METHOD, EQUAL_METHOD, OLD_SCORE_METHOD, UNITNORM_METHOD]
ALL = COMPARATORS+[METHOD]
PRETTY = ['Base', 'LoRARetriever', 'LoGo Norm', 'LoGo Entropy', 'Choice probability Mixture',
          'DPP beta1 equal', 'DPP beta1 Choice-prob', 'DPP beta0.95 equal',
          'DPP beta0.95 responsibility Score', 'DPP beta0.95 equal / expert norm',
          'DPP beta0.95 task/output-fit Score']
CODE = [
    'scripts/run_choice_dpp_b095_fit_score1200.py', 'scripts/continue_choice_dpp_b095_fit_score1200.py',
    'scripts/audit_choice_dpp_b095_fit_score1200.py', 'scripts/jev_dpp_fit_score_router.py',
    'configs/jev_dpp_fit_score.json', 'tests/test_jev_dpp_fit_score.py',
    'scripts/run_choice_dpp_b095_score1200.py', 'scripts/continue_choice_dpp_b095_score1200.py',
    'scripts/audit_choice_dpp_b095_score1200.py', 'tests/test_choice_dpp_b095_score1200.py',
    'configs/jev_dpp_score.json', 'scripts/jev_dpp_score_router.py',
    'scripts/jev_dpp_score_composition.py', 'scripts/run_jev_dpp_score.py',
    'scripts/parameter_dpp_quality_floor.py', 'scripts/parameter_dpp.py',
    'scripts/parameter_dpp_refinement.py', 'scripts/jev_semantic_router.py',
    'scripts/jev_semantic_backend.py', 'scripts/choice_dpp_reference_rng.py',
    'scripts/run_choice_dpp_r16_prob1200.py', 'scripts/run_logo_baselines_v2.py',
    'scripts/logo193_bf16_runtime.py', 'scripts/logo_bf16_runtime.py',
    'scripts/test_jev_semantic_gpu.py', 'scripts/jev_replaced20_scoring.py',
    'scripts/logo193_scoring.py', 'scripts/logo_author_eval_protocol.py',
    'scripts/logo193_topk_audit.py', 'vendor/LoGo/utils/model.py', 'tests/test_jev_dpp_score.py',
]


def location(method):
    if method == METHOD: return OUT
    if method == OLD_SCORE_METHOD: return OLD_SCORE
    if method == UNITNORM_METHOD: return UNITNORM
    if method == EQUAL_METHOD: return EQUAL
    if method == OLD_EQUAL_METHOD: return OLD_EQUAL
    if method == OLD_PROB_METHOD: return OLD_PROB
    return SOURCE


def stop():
    if (OUT/'stop_requested.json').exists(): raise RuntimeError('Own experiment stop requested')


def verify():
    stop(); p = read(OUT/'protocol.json')
    for name, value in p['source_sha256'].items(): assert sha(ROOT/name) == value, name
    for name, value in p['files'].items(): assert sha(OUT/name) == value, name
    for name, value in read(OUT/'previous_manifest.json')['files'].items(): assert sha(ROOT/name) == value, name
    for task, value in p['data_sha256'].items():
        assert sha(ROOT/p['data_root']/Path(*task.split('.', 1))/'test.jsonl') == value
    return p


def prepare():
    if (OUT/'protocol.json').exists(): verify(); print('Already prepared'); return
    OUT.mkdir(parents=True, exist_ok=True)
    config = read(ROOT/'configs/jev_dpp_fit_score.json')
    assert config['algorithm'] == VERSION and (config['rho'], config['eta'], config['beta']) == (16., 1., .95)
    assert config['normalization'] == 's_i / sum_selected(s); individual zero kept; all-zero same-set equal'
    assert config['score_workers'] == 8 and config['long_context'] is True
    requests, choices, cards, kernel, ids, metadata, deps = load_inputs(read(ROOT/'configs/jev_dpp_score.json'))
    reference = read(EQUAL/'protocol.json'); control = read(EQUAL/'mixtures.json')
    source = read(SOURCE/'protocol.json'); frozen = {}
    assert read(EQUAL/'summary.json')['complete'] and read(EQUAL/'independent_completion_audit.json')['passed']
    for method in COMPARATORS:
        directory = location(method); old = read(directory/'protocol.json')
        assert read(directory/'completion_audit.json')['passed']
        assert read(directory/'completion_audit.json')['protocol_sha256'] == sha(directory/'protocol.json')
        for name, value in old['source_sha256'].items(): assert sha(ROOT/name) == value; deps[name] = value
        for name, value in old['files'].items(): assert sha(directory/name) == value
        for name in ['protocol.json', 'summary.json', 'completion_audit.json']:
            frozen[str((directory/name).relative_to(ROOT))] = sha(directory/name)
        previous = None
        for task in source['datasets']:
            d = directory/method/task; m = read(d/'complete.json')
            assert m['samples'] == 50 and m['protocol_sha256'] == sha(directory/'protocol.json')
            assert m['predecessor_end_state_sha256'] == previous
            for name, field in [('records.jsonl', 'records_sha256'), ('end_state.pt', 'end_state_sha256')]:
                assert sha(d/name) == m[field]
            previous = m['end_state_sha256']
            for name in ['complete.json', 'records.jsonl', 'end_state.pt']:
                frozen[str((d/name).relative_to(ROOT))] = sha(d/name)
    router = DPPScoreRouter(None, cards, kernel, ids); selections = {}
    for req in requests:
        rid = req['request_id']; s = router.select(choices[rid])
        for key in ['indices', 'expert_ids', 'k', 'candidates']:
            assert s[key] == control[rid][key], (rid, key)
        assert math.isclose(s['logdet'], control[rid]['logdet'], rel_tol=1e-10, abs_tol=1e-9)
        selections[rid] = s
    save(OUT/'selections.json', selections); save(OUT/'choices.json', choices); save(OUT/'cards.json', cards)
    save(OUT/'requests.json', requests); save(OUT/'pool_metadata.json', metadata)
    for name in ['mapping.json', 'reference_rng.json', 'original_partitions.json']:
        (OUT/name).write_bytes((EQUAL/name).read_bytes())
    save(OUT/'previous_manifest.json', dict(files=frozen))
    tasks = source['datasets']; mapping = read(OUT/'mapping.json')
    maxrid = max(selections, key=lambda rid: selections[rid]['k'])
    longrid = max(requests, key=lambda r: len(r['request']))['request_id']
    smoke = list(dict.fromkeys([maxrid, longrid]+[mapping[t][0] for t in [
        'adversarial_qa.dbert', 'dbpedia_14.dbpedia_14', 'bbh.logical_deduction_three_objects', 'bbh.word_sorting']]))
    save(OUT/'api_smoke_requests.json', smoke)
    for name in CODE:
        deps[name] = sha(ROOT/name); dst = OUT/'code_snapshot'/name
        dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes((ROOT/name).read_bytes())
    fields = ['datasets', 'families', 'samples', 'data_root', 'data_sha256', 'generation', 'precision', 'scoring', 'aggregation']
    p = {name: source[name] for name in fields}
    p.update(version='choice-dpp-b095-task-output-fit-score1200-v1', scope='User-authorized full1200 task/output-contract suitability Score; only rubric changed vs responsibility Score',
        methods=[METHOD], comparison_methods=ALL, rho=16., eta=1., beta=.95, physical_gpu=1,
        selected='Same beta.95 DPP members as frozen equal control; no Score deletion',
        total_per_method=1200, formal_generations=1200, baseline_generations_reused=12000,
        model=config['model'], base_url=config['base_url'], score_workers=8,
        score_target='Independent task and output-contract fit; no uniqueness reward or overlap penalty',
        rubric_id=RUBRIC_ID, expected_actual_models=read(OLD_SCORE/'routing_audit.json')['actual_models'],
        normalization_changed=False, parameter_norm_scaling=False,
        score_instructions=COMMON_RULES_EN+SCORE_EN, score_criteria=RUBRIC_EN,
        score_normalization='s_i/fsum(s); individual zero kept; all-zero same-set equal fallback',
        score_batches='at most16 questions and full selected set in every question',
        score_retry='SDK0; no hidden repetitions; successful batches and requests reused',
        composition='Native sum_i w_i B_i A_i, fusion=False, native scaling1',
        rng='Restore per-request CPU/CUDA to saved beta.95 equal starts; shared original beta1 plan',
        crn_reference_method=EQUAL_METHOD, also_rng_aligned_methods=[OLD_EQUAL_METHOD, EQUAL_METHOD, OLD_SCORE_METHOD, UNITNORM_METHOD],
        historical_other_methods_not_crn_aligned=True,
        primary_comparison=EQUAL_METHOD, inference_image=reference['inference_image'], analysis_image=reference['analysis_image'],
        includes_development_requests=True, original_reserve840_already_evaluated=True, single_seed=True,
        choice_calls=0, noul_calls=0, extra_online_base_forwards=0,
        api_scope='Only Score after fixed DPP selection; smoke responses reused in formal1200',
        source_sha256=deps, files={name: sha(OUT/name) for name in [
            'selections.json', 'choices.json', 'cards.json', 'requests.json', 'pool_metadata.json',
            'mapping.json', 'reference_rng.json', 'original_partitions.json', 'previous_manifest.json', 'api_smoke_requests.json']})
    save(OUT/'protocol.json', p)
    save(OUT/'selection_audit.json', dict(passed=True, requests=1200, matching_control_selections=1200,
        k_mean=statistics.mean(s['k'] for s in selections.values()), k_min=min(s['k'] for s in selections.values()),
        k_max=max(s['k'] for s in selections.values()), api_smoke_requests=smoke, protocol_sha256=sha(OUT/'protocol.json')))
    print('PREPARED', json.dumps(read(OUT/'selection_audit.json')), flush=True)


def score_api(smoke_only=False, replay=False):
    from jev_semantic_backend import ContextBudget, JevBackend
    p = verify(); metadata = read(OUT/'pool_metadata.json'); cards = read(OUT/'cards.json')
    choices = read(OUT/'choices.json'); selections = read(OUT/'selections.json')
    registry = read(ROOT/'reports/parameter_dpp_v1/adapter_registry.json')
    ids = [r['expert_id'] for r in registry]; kernel = np.load(ROOT/'reports/parameter_dpp_v1/parameter_kernel.npy')
    requests = read(OUT/'requests.json'); smoke_ids = read(OUT/'api_smoke_requests.json')
    if smoke_only: requests = [r for r in requests if r['request_id'] in smoke_ids]
    if not smoke_only and not replay: assert read(OUT/'api_smoke_passed.json')['passed']
    key = '' if replay else os.environ.get('OPENROUTER_API_KEY', '').strip()
    if not replay and not key:
        path = Path(os.environ.get('JEV_OPENROUTER_KEY_FILE', '/home/huangshd/.config/jev/openrouter_api_key'))
        if path.is_file():
            if path.stat().st_mode & 0o077: raise ValueError('Credential file must be private (chmod600)')
            key = path.read_text().strip()
    if not replay and not key: raise ValueError('Missing OpenRouter credential; no API calls made')
    environment = dict(sdk_version=version('typesafe-sdk'), numpy_version=np.__version__,
        tokenizer_version=version('tokenizers'), tokenizer_sha256=sha(ROOT/'models/Llama-3.1-8B/tokenizer.json'),
        thread_limits={k: os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']})
    envfile = OUT/'api_environment.json'
    if envfile.exists(): assert read(envfile) == environment
    else: save(envfile, environment)
    from typesafe_sdk import TypeSafeClient, RetryPolicy
    from jev_semantic_router import file_sha
    models = set(); guard = threading.Lock(); abort = threading.Event(); completed = []; errors = []
    def work(req):
        if abort.is_set(): return None
        stop(); rid = req['request_id']; target = OUT/'decisions'/(rid+'.json')
        client = None
        if not replay:
            client = TypeSafeClient(api_key=key, base_url=p['base_url'], model=p['model'], timeout=45, retry=RetryPolicy(max_retries=0))
        try:
            backend = JevBackend(client, OUT/'routing'/rid/'calls',
                digest(dict(protocol_sha256=sha(OUT/'protocol.json'), request_id=rid, environment=environment)),
                ContextBudget(ROOT/'models/Llama-3.1-8B/tokenizer.json'), key, replay or target.exists())
            router = DPPScoreRouter(backend, cards, kernel, ids)
            d = router.route(req['request'], choices[rid])
            assert d['dpp'] == selections[rid]
            assert backend.actual_model in p['expected_actual_models'], 'Visible Jev version differs from frozen responsibility-Score control'
            d.update(request_id=rid, actual_model=backend.actual_model,
                protocol_sha256=sha(OUT/'protocol.json'),
                **{k: metadata[k] for k in ['pool_sha256', 'cards_sha256', 'kernel_sha256']})
            decision_weights(d, metadata)
            with guard:
                models.add(backend.actual_model)
                if len(models) != 1: abort.set(); raise ValueError('Visible Score model version changed')
            if target.exists(): assert read(target) == d
            else:
                assert not replay; save(target, d)
            return dict(request_id=rid, k=d['k'], nonzero_weight_k=d['nonzero_weight_k'],
                weight_fallback_reason=d['weight_fallback_reason'], stats=backend.stats(), actual_model=backend.actual_model,
                decision_sha256=file_sha(target))
        finally:
            if client: client.close()
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1 if smoke_only else p['score_workers']) as executor:
        futures = {executor.submit(work, req): req['request_id'] for req in requests}
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
                if result: completed.append(result)
            except Exception as exc:
                abort.set(); message = str(exc).replace(key, '[REDACTED]') if key else str(exc)
                errors.append(dict(request_id=futures[future], error=message))
            save(OUT/('api_smoke_status.json' if smoke_only else 'routing_status.json'), dict(
                complete=False, completed=len(completed), expected=len(requests), errors=errors,
                models=sorted(models), elapsed=time.monotonic()-started, replay_only=replay))
            print('SCORE', len(completed), '/', len(requests), 'errors', len(errors), flush=True)
    assert not errors and len(completed) == len(requests), 'Incomplete Score phase; successes retained, see routing status'
    summary = dict(passed=True, complete=True, requests=len(completed), actual_models=sorted(models),
        seconds_this_invocation=time.monotonic()-started, replay_only=replay,
        successful_api_calls=sum(r['stats']['successful_calls'] for r in completed),
        api_attempts=sum(r['stats']['attempts'] for r in completed),
        unresolved_attempts=sum(r['stats']['unresolved'] for r in completed),
        input_tokens=sum(r['stats']['input_tokens'] for r in completed),
        output_tokens=sum(r['stats']['output_tokens'] for r in completed),
        score_questions=sum(r['stats']['question_attempts'] for r in completed),
        all_zero_fallbacks=sum(r['weight_fallback_reason'] is not None for r in completed),
        protocol_sha256=sha(OUT/'protocol.json'))
    if smoke_only: save(OUT/'api_smoke_passed.json', summary)
    elif replay: save(OUT/'score_replay_audit.json', dict(summary, api_calls_this_invocation=0))
    else:
        mixtures = {}
        for req in requests:
            rid = req['request_id']; d = read(OUT/'decisions'/(rid+'.json'))
            index, weight = decision_weights(d, metadata)
            mixtures[rid] = dict(indices=index, weights=weight, expert_ids=d['selected_expert_ids'], k=d['k'],
                nonzero_weight_k=d['nonzero_weight_k'], scores=d['scores'],
                weight_fallback_reason=d['weight_fallback_reason'], decision_sha256=sha(OUT/'decisions'/(rid+'.json')))
        save(OUT/'mixtures.json', mixtures)
        save(OUT/'routing_manifest.json', dict(mixtures_sha256=sha(OUT/'mixtures.json'),
            decisions={r['request_id']: sha(OUT/'decisions'/(r['request_id']+'.json')) for r in requests}))
        summary['mixtures_sha256'] = sha(OUT/'mixtures.json'); save(OUT/'routing_audit.json', summary)
        save(OUT/'routing_status.json', dict(summary, completed=1200, expected=1200))
    print('SCORE PHASE PASSED', json.dumps(summary), flush=True)


def verify_routing():
    p = verify(); audit = read(OUT/'routing_audit.json'); manifest = read(OUT/'routing_manifest.json')
    assert audit['passed'] and audit['requests'] == 1200
    assert sha(OUT/'mixtures.json') == audit['mixtures_sha256'] == manifest['mixtures_sha256']
    metadata = read(OUT/'pool_metadata.json'); selections = read(OUT/'selections.json'); mix = read(OUT/'mixtures.json')
    for rid, value in mix.items():
        path = OUT/'decisions'/(rid+'.json'); assert sha(path) == manifest['decisions'][rid] == value['decision_sha256']
        d = read(path); indices, weights = decision_weights(d, metadata)
        assert indices == value['indices'] == selections[rid]['indices'] and weights == value['weights']
    return p, mix


def evaluation(out, runtime, mixtures=None):
    from run_logo_baselines_v2 import Evaluation
    from jev_replaced20_scoring import SCORER
    class ScoreEvaluation(Evaluation):
        def __init__(self):
            super().__init__(out, METHOD, runtime=runtime, scorer=SCORER)
            self.mapping = read(OUT/'mapping.json')
            self.mixtures = mixtures if mixtures is not None else read(OUT/'mixtures.json')
            self.reference = read(OUT/'reference_rng.json')
            self.cpu_reference = self.torch.tensor(self.reference['cpu_rng_state'], dtype=self.torch.uint8)
        def retrieve(self, dataset, index):
            m = self.mixtures[self.mapping[dataset][index]]
            return m['indices'], m['weights'], []
        def predict(self, row, index):
            stop(); rid = self.mapping[row['_dataset']][index]; ref = self.reference['requests'][rid]
            self.torch.set_rng_state(self.cpu_reference)
            self.torch.cuda.set_rng_state(self.torch.tensor(cuda_state_bytes(ref['seed'], ref['start_offset']), dtype=self.torch.uint8))
            result = super().predict(row, index)
            seed, offset = decode_cuda_state(self.torch.cuda.get_rng_state().tolist())
            assert seed == 0 and offset == ref['start_offset']+4*result['generated_tokens']
            assert self.torch.equal(self.torch.get_rng_state(), self.cpu_reference)
            result.update(rng_reference_method=EQUAL_METHOD, rng_start_offset=ref['start_offset'],
                          rng_end_offset=offset, rng_seed=seed)
            return result
    return ScoreEvaluation()


def adapt():
    """Pre-API GPU engineering checks, never a Score quality result."""
    from logo193_bf16_runtime import Runtime193
    from test_jev_semantic_gpu import check_packing
    p = verify(); runtime = Runtime193(); equal = read(EQUAL/'mixtures.json')
    extreme = max(equal.values(), key=lambda m: m['k']); ids = extreme['indices']; k = len(ids)
    checks = [check_packing(runtime, ids, extreme['weights']),
        check_packing(runtime, ids, [1.]+[0.]*(k-1)),
        check_packing(runtime, ids, [4/(4+k-1)]+[1/(4+k-1)]*(k-1))]
    runtime.activate([]); runtime.check_activation([], [])
    probe = evaluation(OUT, runtime, equal); probe.reset(); replayed = []
    for task in ['adversarial_qa.dbert', 'duorc.ParaphraseRC', 'bbh.causal_judgement', 'bbh.word_sorting']:
        data = rows(ROOT/p['data_root']/Path(*task.split('.', 1))/'test.jsonl')
        old = rows(EQUAL/EQUAL_METHOD/task/'records.jsonl')
        for i in [0, 17]:
            r = probe.predict(dict(data[i], _dataset=task), i)
            for key in ['output_tokens', 'prediction', 'score', 'indices', 'weights', 'input_ids_sha256']:
                assert r[key] == old[i][key], ('GPU1 vs oldGPU1', task, i, key)
            replayed.append(dict(task=task, index=i, tokens_identical=True))
    save(OUT/'adaptation_passed.json', dict(passed=True, physical_gpu=1, packing=checks,
        synthetic_weights_only=True, beta095_equal_reference_replays=replayed, generations=8,
        base_isolation=True, protocol_sha256=sha(OUT/'protocol.json')))


def preflight():
    import torch
    from logo193_bf16_runtime import Runtime193
    from test_jev_semantic_gpu import check_packing
    p, mixtures = verify_routing(); assert read(OUT/'adaptation_passed.json')['passed']
    assert read(OUT/'score_replay_audit.json')['passed']
    runtime = Runtime193(); assert runtime.model.generation_config.eos_token_id == 128001
    extreme = max(mixtures.values(), key=lambda r: r['k'])
    concentrated = max(mixtures.values(), key=lambda r: max(r['weights']))
    checks = [check_packing(runtime, m['indices'], m['weights']) for m in [extreme, concentrated]]
    runtime.activate([]); runtime.check_activation([], [])
    tasks = ['adversarial_qa.dbert', 'dbpedia_14.dbpedia_14', 'bbh.logical_deduction_three_objects']
    smoke = copy.deepcopy(p); smoke.update(smoke_only=True, datasets=tasks, samples={t: 2 for t in tasks})
    full, resumed = OUT/'preflight/uninterrupted', OUT/'preflight/resumed'
    for path in [full, resumed]: save(path/'protocol.json', smoke)
    engine = evaluation(full, runtime)
    for i, task in enumerate(tasks): assert engine.evaluate(task, i)
    engine = evaluation(resumed, runtime)
    if not (resumed/METHOD/tasks[0]/'complete.json').exists():
        assert not engine.evaluate(tasks[0], 0, stop_after=1)
        with (resumed/METHOD/tasks[0]/'records.jsonl').open('ab') as f: f.write(b'UNCOMMITTED_INVALID_TAIL\xff\n')
    torch.rand(7, device='cuda'); torch.rand(7); np.random.rand(7); random.random(); runtime.activate([])
    engine = evaluation(resumed, runtime)
    for i, task in enumerate(tasks):
        assert engine.evaluate(task, i)
        a, b = rows(full/METHOD/task/'records.jsonl'), rows(resumed/METHOD/task/'records.jsonl')
        assert [{k: v for k, v in r.items() if k != 'seconds'} for r in a] == [{k: v for k, v in r.items() if k != 'seconds'} for r in b]
        x = torch.load(full/METHOD/task/'end_state.pt', map_location='cpu', weights_only=True)
        y = torch.load(resumed/METHOD/task/'end_state.pt', map_location='cpu', weights_only=True)
        for name in ['cpu_rng', 'cuda_rng']: assert torch.equal(x[name], y[name])
        for name in ['active', 'numpy_rng', 'python_rng']: assert x[name] == y[name]
    save(OUT/'preflight/passed.json', dict(passed=True, physical_gpu=1, packing=checks, generations=12,
        real_score_weights=True, uninterrupted_resume_tokens_all_rng_equal=True,
        uncommitted_tail_recovery=True, base_isolation=True, protocol_sha256=sha(OUT/'protocol.json')))


def run():
    from logo193_bf16_runtime import Runtime193
    p, _ = verify_routing(); assert read(OUT/'preflight/passed.json')['passed']
    runtime = Runtime193(); assert runtime.model.generation_config.eos_token_id == 128001
    save(OUT/METHOD/'environment.json', dict(generation_config=runtime.model.generation_config.to_dict(),
        protocol_sha256=sha(OUT/'protocol.json'), physical_gpu=1, rng=p['rng']))
    engine = evaluation(OUT, runtime)
    for position, task in enumerate(p['datasets']): assert engine.evaluate(task, position)
    save(OUT/METHOD/'done.json', dict(complete=True, samples=1200, protocol_sha256=sha(OUT/'protocol.json'), memory=runtime.memory()))
    save(OUT/METHOD/'status.json', dict(status='complete', total_completed=1200, total_expected=1200, updated_unix=time.time()))


def weight_features(m):
    w = np.asarray(m['weights'], dtype=float); k = len(w)
    return dict(k=k, nonzero_weight_k=int((w > 0).sum()), max_weight=float(w.max()),
        entropy=float(-sum(x*math.log(x) for x in w if x > 0)),
        effective_weight_count=float(1/np.dot(w, w)),
        all_zero_fallback=m['weight_fallback_reason'] is not None,
        distance_to_equal_l1=float(abs(w-1/k).sum()))


def analyze():
    import torch
    from transformers import AutoTokenizer
    from jev_replaced20_scoring import score
    from logo193_topk_audit import validate_topk_with_ties
    p, mixtures = verify_routing(); assert read(OUT/METHOD/'done.json')['complete']
    tok = AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B', local_files_only=True)
    mapping = read(OUT/'mapping.json'); partition = read(OUT/'original_partitions.json'); reference = read(OUT/'reference_rng.json')
    equal = read(EQUAL/'mixtures.json'); equal_rows = {t: rows(EQUAL/EQUAL_METHOD/t/'records.jsonl') for t in p['datasets']}
    mix = {METHOD: mixtures, EQUAL_METHOD: equal, OLD_EQUAL_METHOD: read(OLD_EQUAL/'mixtures.json'),
           OLD_PROB_METHOD: read(OLD_PROB/'mixtures.json'), 'jev_choice_mixture': read(SOURCE/'mixtures.json'),
           OLD_SCORE_METHOD: read(OLD_SCORE/'mixtures.json'), UNITNORM_METHOD: read(UNITNORM/'mixtures.json')}
    arrays = {}; units = []; request_scores = []; audited = 0; controls = 0
    for method in ALL:
        root = location(method); protocol_hash = sha(root/'protocol.json'); previous = None
        active = list(range(193)) if method.startswith('logo_') else []; arrays[method] = []
        for task in p['datasets']:
            directory = root/method/task; meta = read(directory/'complete.json')
            data = rows(ROOT/p['data_root']/Path(*task.split('.', 1))/'test.jsonl'); records = rows(directory/'records.jsonl')
            assert len(data) == len(records) == 50 and meta['protocol_sha256'] == protocol_hash
            assert meta['input_sha256'] == p['data_sha256'][task]
            assert meta['records_sha256'] == sha(directory/'records.jsonl') and meta['end_state_sha256'] == sha(directory/'end_state.pt')
            assert meta['predecessor_end_state_sha256'] == previous; previous = meta['end_state_sha256']; aliases = []
            for i, (r, gold) in enumerate(zip(records, data)):
                rid = mapping[task][i]; assert r['index'] == i
                assert r['probe_active' if method.startswith('logo_') else 'previous_active'] == active
                if method == 'base': assert r['indices'] == r['weights'] == []
                elif method in mix:
                    m = mix[method][rid]; assert r['indices'] == m['indices'] and r['weights'] == m['weights']
                elif method == 'loraretriever': assert len(r['indices']) == 20 and r['weights'] == [.05]*20
                else:
                    cpu = np.argsort(-np.asarray(r['routing_scores']), kind='stable')[:20].tolist()
                    validate_topk_with_ties(r['routing_scores'], r['indices'], r['weights'], cpu)
                text = tok.decode(r['output_tokens'], skip_special_tokens=True).strip(); sc = score(text, gold['completion'], task)
                assert r['prediction'] == sc['scored_text'] and r['score'] == sc['primary']
                ids = np.asarray(tok.encode(gold['context'], truncation=True, max_length=2048), dtype=np.int64)
                assert len(ids) == r['input_tokens'] and hashlib.sha256(ids.tobytes()).hexdigest() == r['input_ids_sha256']
                assert len(r['output_tokens']) == r['generated_tokens'] <= 256
                if method == METHOD:
                    ref = reference['requests'][rid]
                    assert r['rng_start_offset'] == ref['start_offset'] and r['rng_seed'] == 0
                    assert r['rng_end_offset'] == ref['start_offset']+4*r['generated_tokens']
                    assert r['rng_reference_method'] == EQUAL_METHOD
                    if r['indices'] == equal[rid]['indices'] and r['weights'] == equal[rid]['weights']:
                        assert r['output_tokens'] == equal_rows[task][i]['output_tokens']; controls += 1
                active = r['indices']; aliases.append(sc['all_alias_sensitivity']); audited += 1
                request_scores.append(dict(method=method, task=task, family=p['families'][task], request_id=rid,
                    original_partition=partition[rid], em=float(r['score']), all_alias=float(sc['all_alias_sensitivity']), k=len(r['indices'])))
            state = torch.load(directory/'end_state.pt', map_location='cpu', weights_only=True)
            assert state['active'] == active and state['method'] == method and state['protocol_sha256'] == protocol_hash
            if method == METHOD:
                assert state['cuda_rng'].tolist() == cuda_state_bytes(0, records[-1]['rng_end_offset'])
                assert state['cpu_rng'].tolist() == reference['cpu_rng_state']
            assert abs(statistics.mean(r['score'] for r in records)-meta['average']) < 1e-12
            arrays[method].append([r['score'] for r in records])
            units.append(dict(method=method, task=task, family=p['families'][task], n=50,
                em=statistics.mean(r['score'] for r in records), all_alias_em=statistics.mean(aliases), seconds=sum(r['seconds'] for r in records)))
        arrays[method] = np.asarray(arrays[method], dtype=float)
    assert audited == 13200
    totals = {m: aggregate(a, p) for m, a in arrays.items()}
    for method in COMPARATORS:
        for key in ['macro', 'same_source', 'bbh']:
            assert abs(totals[method][key]-read(location(method)/'summary.json')['totals'][method][key]) < 1e-12
    comparisons = {m: dict(bootstrap_delta(arrays[METHOD]-arrays[m], p),
        matched_starting_rng=m in [EQUAL_METHOD, OLD_EQUAL_METHOD, OLD_SCORE_METHOD, UNITNORM_METHOD],
        same_dpp_selection=m in [EQUAL_METHOD, OLD_SCORE_METHOD, UNITNORM_METHOD]) for m in COMPARATORS}
    groups = {}
    for name, n in [('development', 10), ('holdout', 5), ('reserve', 35)]:
        positions = {t: [i for i, rid in enumerate(mapping[t]) if partition[rid] == name] for t in p['datasets']}
        assert all(len(v) == n for v in positions.values())
        groups[name] = dict(requests=24*n, totals={m: aggregate(a, p, positions) for m, a in arrays.items()},
            comparisons={m: bootstrap_delta(arrays[METHOD]-arrays[m], p, positions=positions) for m in COMPARATORS})
    features = [dict(request_id=rid, **weight_features(m)) for rid, m in mixtures.items()]
    diagnostics = {key: statistics.mean(r[key] for r in features) for key in [
        'k', 'nonzero_weight_k', 'max_weight', 'entropy', 'effective_weight_count', 'distance_to_equal_l1']}
    diagnostics.update(all_zero_fallbacks=sum(r['all_zero_fallback'] for r in features), same_operator_controls=controls)
    summary = dict(complete=True, audit_passed=True, requests=1200, methods=ALL, totals=totals,
        comparisons=comparisons, original_partition_results=groups, weight_diagnostics=diagnostics,
        routing=read(OUT/'routing_audit.json'), single_seed=True, physical_gpu=1,
        baseline_generations_reused=12000, new_formal_generations=1200,
        includes_development_requests=True, original_reserve840_already_evaluated=True,
        protocol_sha256=sha(OUT/'protocol.json'))
    dest = OUT/'comparison'; dest.mkdir(exist_ok=True)
    csvsave(dest/'request_scores.csv', request_scores); csvsave(dest/'unit_scores.csv', units)
    csvsave(dest/'weight_features.csv', features)
    csvsave(dest/'family_scores.csv', [dict(family=f, **{m: totals[m]['families'][f] for m in ALL}) for f in sorted(totals[METHOD]['families'])])
    save(OUT/'summary.json', summary); report(summary); plot(summary); verify_routing()
    save(OUT/'completion_audit.json', dict(passed=True, records_audited=13200, new_generations=1200,
        old_ten_scores_reproduced=True, unchanged_sources=True, all_tokens_rescored=True,
        all_inputs_weights_and_checkpoint_chains=True, rng_starts_verified=1200,
        same_operator_control_token_matches=controls, protocol_sha256=sha(OUT/'protocol.json')))


def report(s):
    dest = OUT/'comparison'; table = ['|方法|全部20家族宏EM|同源12家族|BBH8|', '|---|---:|---:|---:|']
    for method, label in zip(ALL, PRETTY):
        v = s['totals'][method]; table.append(f"|{label}|{v['macro']:.2%}|{v['same_source']:.2%}|{v['bbh']:.2%}|")
    lines = ['# Choice＋质量下限Parameter DPP＋任务/输出适配Score：1200请求', '',
        'GPU1；rho16 eta1 beta.95；同一193池/1200请求/20家族/24子集。选集与beta.95等权/旧Score完全相同，只修改Score目标为独立任务与输出契约适配，系数仍s/fsum(s)，无温度/插值/范数缩放；单零保留、全零同集合等权。', '',
        '主要对照：beta.95等权，逐请求CPU/CUDA采样起点匹配，保持原BF16/.6/.9/50/2048/256/EOS128001与首行EM/QA首参考。其他历史方法成绩冻结复用；旧beta1等权也共享起点，其余方法未逐请求RNG对齐。', '']+table
    lines += ['', '|相对方法|宏EM差pp|95%区间pp|胜/平/负|同选集|采样起点匹配|', '|---|---:|---|---|---|---|']
    for method, c in s['comparisons'].items():
        lines.append(f"|{method}|{100*c['delta']:+.2f}|[{100*c['ci95'][0]:+.2f},{100*c['ci95'][1]:+.2f}]|{c['wins']}/{c['ties']}/{c['losses']}|{c['same_dpp_selection']}|{c['matched_starting_rng']}|")
    lines += ['', '## 权重与成本', '', '```json', json.dumps(s['weight_diagnostics'], indent=2), '```', '',
        '```json', json.dumps(s['routing'], indent=2), '```', '',
        '## 原划分补充结果', '', '全部1200包含240开发、120旧pilot与840前轮已评请求；840不是全新保留测试。']
    for name, group in s['original_partition_results'].items():
        lines += ['', f"### {name}：{group['requests']}条", '', '|方法|宏20|同源12|BBH8|', '|---|---:|---:|---:|']
        for method, label in zip(ALL, PRETTY):
            v = group['totals'][method]; lines.append(f"|{label}|{v['macro']:.2%}|{v['same_source']:.2%}|{v['bbh']:.2%}|")
    lines += ['', '单seed；任务内配对bootstrap2000、seed20261103，十项区间未多重校正，不作为跨seed稳定性保证。Score是描述下的任务/输出适配代理，不能仅凭分数称最优参数权重；新旧Score权重映射均为s/fsum(s)。QA全别名敏感性另见CSV；不修改主评分。', '',
        '旧12000＋新1200共13200记录全部重解码/评分，来源、实际系数、输入与状态链核验。']
    (dest/'report.md').write_text('\n'.join(lines)+'\n'); (dest/'result_table.md').write_text('\n'.join(table)+'\n')


def plot(s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest = OUT/'comparison'
    cells = [[label]+[f"{100*s['totals'][method][key]:.2f}" for key in ['macro', 'same_source', 'bbh']] for method, label in zip(ALL, PRETTY)]
    fig, ax = plt.subplots(figsize=(13.5, 6.4)); ax.axis('off')
    tab = ax.table(cellText=cells, colLabels=['Method', 'Macro20 EM%', 'Source12', 'BBH8'], cellLoc='center', loc='center', colWidths=[.49, .17, .17, .17])
    tab.auto_set_font_size(False); tab.set_fontsize(10); tab.scale(1, 1.8)
    for col in range(4): tab[(len(ALL), col)].set_facecolor('#f7dfbf')
    for ext in ['png', 'pdf']: fig.savefig(dest/('result_table.'+ext), dpi=200, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    features = read(OUT/'mixtures.json')
    axes[0].hist([max(m['weights']) for m in features.values()], bins=20, color='#397f96')
    axes[0].set(title='Score maximum coefficient', xlabel='max weight', ylabel='Requests')
    for i, method in enumerate(COMPARATORS):
        c = s['comparisons'][method]; color = '#c97832' if method == EQUAL_METHOD else '#397f96'
        axes[1].plot(np.array(c['ci95'])*100, [i, i], color=color); axes[1].scatter(100*c['delta'], i, color=color)
    axes[1].set_yticks(range(len(COMPARATORS)), PRETTY[:-1]); axes[1].invert_yaxis()
    axes[1].axvline(0, color='black', linestyle='--'); axes[1].set(xlabel='Macro EM difference (pp)', title='Orange: same DPP set and matched RNG')
    for ext in ['png', 'pdf']: fig.savefig(dest/('score_diagnostics.'+ext), dpi=180)
    plt.close(fig)


def api_chain():
    """Credential stays in this process; successful new-rubric calls are reused."""
    import fcntl
    import getpass
    assert read(OUT/'adaptation_passed.json')['passed']
    lock = (OUT/'api_chain.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    key = os.environ.get('OPENROUTER_API_KEY', '').strip()
    path = Path(os.environ.get('JEV_OPENROUTER_KEY_FILE', '/home/huangshd/.config/jev/openrouter_api_key'))
    if not key and path.is_file():
        if path.stat().st_mode & 0o077: raise ValueError('Credential file must be private')
        key = path.read_text().strip()
    if not key: key = getpass.getpass('OpenRouter credential (hidden, memory only): ').strip()
    if not key: raise ValueError('Missing credential')
    os.environ['OPENROUTER_API_KEY'] = key
    try:
        score_api(smoke_only=True)
        score_api()
        score_api(replay=True)
        save(OUT/'host_score_passed.json', dict(passed=True, requests=1200,
            new_rubric=True, replay_api_calls=0, credential_persisted=False,
            protocol_sha256=sha(OUT/'protocol.json')))
    finally:
        os.environ.pop('OPENROUTER_API_KEY', None)
        key = ''


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['prepare', 'adapt', 'api-smoke', 'score', 'replay', 'api-chain', 'preflight', 'run', 'analyze'])
    args = ap.parse_args()
    if args.stage == 'api-smoke': score_api(smoke_only=True)
    elif args.stage == 'score': score_api()
    elif args.stage == 'replay': score_api(replay=True)
    elif args.stage == 'api-chain': api_chain()
    else: globals()[args.stage]()
