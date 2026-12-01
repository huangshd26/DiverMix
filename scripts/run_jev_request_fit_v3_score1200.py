"""Frozen new Score collection: prepare -> smoke -> score -> replay, no generation.

Credentials are read by getpass into process memory only. Every API call has
one target and one question. Interrupted requests replay successful target calls.
"""
import argparse
import concurrent.futures
import getpass
from importlib.metadata import version
import json
import os
from pathlib import Path
import threading
import time

import numpy as np

from jev_dpp_request_fit_router import RequestFitScoreRouter, decision_weights, VERSION, RUBRIC_ID
from jev_semantic_router import atomic as save, digest, file_sha as sha
from jev_semantic_backend import ContextBudget, JevBackend
from run_jev_dpp_score import load_inputs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/choice_dpp_request_fit_v3_1200_crn'
REFERENCE = ROOT/'reports/choice_dpp_b095_score1200_gpu1_crn'
EQUAL = ROOT/'reports/choice_dpp_b095_equal1200_crn'
PARAM = ROOT/'reports/parameter_dpp_v1'
CODE = ['scripts/run_jev_request_fit_v3_score1200.py', 'scripts/jev_dpp_request_fit_router.py',
        'scripts/jev_request_contract.py', 'configs/jev_request_fit_score_v3.json',
        'scripts/choice_dpp_score_softmax.py', 'scripts/jev_dpp_score_router.py',
        'scripts/parameter_dpp_quality_floor.py', 'scripts/parameter_dpp.py',
        'scripts/parameter_dpp_refinement.py', 'scripts/jev_semantic_router.py',
        'scripts/jev_semantic_backend.py', 'scripts/run_jev_dpp_score.py',
        'tests/test_jev_request_fit_v3.py']


def read(path): return json.loads(path.read_text())


def stop():
    if (OUT/'stop_requested.json').exists(): raise RuntimeError('Own experiment stop requested')


def verify():
    stop()
    p = read(OUT/'score_protocol.json')
    for name, value in p['source_sha256'].items(): assert sha(ROOT/name) == value, name
    for name, value in p['files'].items(): assert sha(OUT/name) == value, name
    assert p['rubric_id'] == RUBRIC_ID and p['algorithm_version'] == VERSION
    return p


def prepare():
    if (OUT/'score_protocol.json').exists(): verify(); print('Score protocol already frozen'); return
    OUT.mkdir(parents=True, exist_ok=True)
    requests, choices, cards, kernel, ids, metadata, deps = load_inputs(read(ROOT/'configs/jev_dpp_score.json'))
    assert read(REFERENCE/'independent_completion_audit.json')['passed']
    assert read(EQUAL/'independent_completion_audit.json')['passed']
    selections = read(REFERENCE/'selections.json'); control = read(EQUAL/'mixtures.json')
    assert cards == read(REFERENCE/'cards.json') and metadata == read(REFERENCE/'pool_metadata.json')
    for req in requests:
        rid = req['request_id']; s = selections[rid]
        assert s['expert_ids'] == control[rid]['expert_ids'] and s['indices'] == control[rid]['indices']
    for name, value in [('requests.json', requests), ('choices.json', choices), ('cards.json', cards),
                        ('pool_metadata.json', metadata), ('selections.json', selections)]:
        save(OUT/name, value)
    for name in ['mapping.json', 'original_partitions.json', 'reference_rng.json']:
        (OUT/name).write_bytes((EQUAL/name).read_bytes())
    mapping = read(OUT/'mapping.json')
    smoke = list(dict.fromkeys([max(selections, key=lambda rid: selections[rid]['k']),
        max(requests, key=lambda r: len(r['request']))['request_id']] +
        [mapping[t][0] for t in ['adversarial_qa.dbert', 'dbpedia_14.dbpedia_14',
                                'bbh.logical_deduction_three_objects', 'bbh.web_of_lies']]))
    save(OUT/'api_smoke_requests.json', smoke)
    old_audit = read(ROOT/'reports/jev_request_fit_score_v3_preparation/audit.json')
    for name, value in old_audit['implementation_sha256'].items():
        assert sha(ROOT/name) == value; deps[name] = value
    for name in CODE:
        deps[name] = sha(ROOT/name)
        dest = OUT/'score_code_snapshot'/name
        dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes((ROOT/name).read_bytes())
    for name in ['selections.json', 'cards.json', 'pool_metadata.json', 'routing_audit.json']:
        deps[str((REFERENCE/name).relative_to(ROOT))] = sha(REFERENCE/name)
    files = ['requests.json', 'choices.json', 'cards.json', 'pool_metadata.json', 'selections.json',
             'mapping.json', 'original_partitions.json', 'reference_rng.json', 'api_smoke_requests.json']
    p = dict(version='jev-request-fit-v3-score1200-v1', algorithm_version=VERSION, rubric_id=RUBRIC_ID,
        model='typesafe/jev-1.14', base_url='https://openrouter.ai/api',
        expected_actual_models=read(REFERENCE/'routing_audit.json')['actual_models'],
        score_workers=16, long_context=True, rho=16., eta=1., beta=.95, weight_temperature=1.,
        requests=1200, expected_successful_target_calls=16891,
        scope='New isolated target Score from raw request, shared contract and frozen card; no generation',
        transmitted='original request + shared request-only contract + one public expert card; no gold or outputs',
        retries='at most 3 attempts for explicit transient errors; no retry for authentication, credits or model drift',
        source_sha256=deps, files={name:sha(OUT/name) for name in files})
    save(OUT/'score_protocol.json', p)
    verify(); print('SCORE PROTOCOL FROZEN', sha(OUT/'score_protocol.json'), flush=True)


def transient(exc):
    text = str(exc).lower()
    if any(x in text for x in ['401', '402', '403', 'credit', 'unauthorized', 'model version']): return False
    return any(x in text for x in ['timeout', 'timed out', 'connection', '429', 'rate limit',
                                  '500', '502', '503', '504', 'remoteprotocol', 'temporarily'])


def collect(smoke=False, replay=False, secret=''):
    from typesafe_sdk import TypeSafeClient, RetryPolicy
    p = verify(); metadata = read(OUT/'pool_metadata.json'); cards = read(OUT/'cards.json')
    choices = read(OUT/'choices.json'); selections = read(OUT/'selections.json')
    ids = [r['expert_id'] for r in read(PARAM/'adapter_registry.json')]
    kernel = np.load(PARAM/'parameter_kernel.npy', allow_pickle=False)
    requests = read(OUT/'requests.json')
    if smoke: requests = [r for r in requests if r['request_id'] in read(OUT/'api_smoke_requests.json')]
    elif not replay: assert read(OUT/'api_smoke_passed.json')['passed']
    if not replay and not secret: raise ValueError('Missing credential; no API calls made')
    environment = dict(sdk_version=version('typesafe-sdk'), numpy_version=np.__version__,
        tokenizer_version=version('tokenizers'), tokenizer_sha256=sha(ROOT/'models/Llama-3.1-8B/tokenizer.json'),
        thread_limits={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']})
    if (OUT/'api_environment.json').exists(): assert environment == read(OUT/'api_environment.json')
    else: save(OUT/'api_environment.json', environment)
    aborted = threading.Event(); completed = []; errors = []; models = set()

    def work(req):
        if aborted.is_set(): return None
        stop(); rid = req['request_id']; target = OUT/'decisions'/(rid+'.json')
        client = None if replay else TypeSafeClient(api_key=secret, base_url=p['base_url'], model=p['model'],
            timeout=60, retry=RetryPolicy(max_retries=0))
        try:
            backend = JevBackend(client, OUT/'routing'/rid/'calls',
                digest(dict(protocol_sha256=sha(OUT/'score_protocol.json'), request_id=rid, environment=environment)),
                ContextBudget(ROOT/'models/Llama-3.1-8B/tokenizer.json'), secret, replay or target.exists())
            router = RequestFitScoreRouter(backend, cards, kernel, ids, temperature=1.)
            for attempt in range(3):
                try:
                    d = router.route(req['request'], choices[rid]); break
                except Exception as exc:
                    if replay or not transient(exc) or attempt == 2: raise
                    time.sleep(1+attempt)
            assert d['dpp'] == selections[rid], 'DPP selection changed'
            assert backend.actual_model in p['expected_actual_models'], 'Actual Score model version drift'
            d.update(request_id=rid, actual_model=backend.actual_model,
                protocol_sha256=sha(OUT/'score_protocol.json'),
                **{k:metadata[k] for k in ['pool_sha256','cards_sha256','kernel_sha256']})
            decision_weights(d, metadata)
            if target.exists(): assert read(target) == d
            else:
                assert not replay; save(target, d)
            return dict(request_id=rid, actual_model=backend.actual_model, stats=backend.stats())
        finally:
            if client: client.close()

    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1 if smoke else p['score_workers']) as pool:
        pending = {pool.submit(work, r):r['request_id'] for r in requests}
        for future in concurrent.futures.as_completed(pending):
            try:
                result = future.result()
                if result: completed.append(result); models.add(result['actual_model'])
            except Exception as exc:
                aborted.set()
                text = str(exc).replace(secret, '[REDACTED]') if secret else str(exc)
                errors.append(dict(request_id=pending[future], error=text))
            state = dict(complete=False, completed=len(completed), expected=len(requests), errors=errors,
                         models=sorted(models), seconds=time.monotonic()-started, replay_only=replay)
            save(OUT/('api_smoke_status.json' if smoke else 'routing_status.json'), state)
            if len(completed) % 10 == 0 or errors:
                print('SCORE',len(completed),'/',len(requests),'errors',len(errors),flush=True)
    if errors or len(completed) != len(requests):
        raise RuntimeError('Incomplete Score phase; cached successes retained; see routing status')
    assert models == set(p['expected_actual_models'])
    summary = dict(passed=True, complete=True, requests=len(requests), actual_models=sorted(models),
        seconds_this_invocation=time.monotonic()-started, replay_only=replay,
        successful_api_calls=sum(r['stats']['successful_calls'] for r in completed),
        api_attempts=sum(r['stats']['attempts'] for r in completed),
        unresolved_attempts=sum(r['stats']['unresolved'] for r in completed),
        input_tokens=sum(r['stats']['input_tokens'] for r in completed),
        output_tokens=sum(r['stats']['output_tokens'] for r in completed),
        score_questions=sum(r['stats']['question_attempts'] for r in completed),
        protocol_sha256=sha(OUT/'score_protocol.json'))
    if smoke: save(OUT/'api_smoke_passed.json', summary)
    elif replay: save(OUT/'score_replay_audit.json', dict(summary, api_calls_this_invocation=0))
    else:
        mixtures = {}; decisions = {}
        for req in requests:
            rid = req['request_id']; path = OUT/'decisions'/(rid+'.json'); d = read(path)
            indices, weights = decision_weights(d, metadata)
            mixtures[rid] = dict(indices=indices, weights=weights, expert_ids=d['selected_expert_ids'],
                k=d['k'], nonzero_weight_k=d['nonzero_weight_k'], scores=d['scores'],
                weight_fallback_reason=None, weight_temperature=1., decision_sha256=sha(path))
            decisions[rid] = sha(path)
        save(OUT/'mixtures.json', mixtures)
        save(OUT/'routing_manifest.json', dict(mixtures_sha256=sha(OUT/'mixtures.json'), decisions=decisions))
        save(OUT/'routing_audit.json', dict(summary, mixtures_sha256=sha(OUT/'mixtures.json')))
    print('SCORE PHASE PASSED',len(requests),'replay',replay,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare','api-chain','replay'])
    args = parser.parse_args()
    if args.stage == 'prepare': prepare(); return
    if args.stage == 'replay': collect(replay=True); return
    verify()
    secret = os.environ.get('OPENROUTER_API_KEY','').strip()
    path = Path(os.environ.get('JEV_OPENROUTER_KEY_FILE','/home/huangshd/.config/jev/openrouter_api_key'))
    if not secret and path.is_file():
        if path.stat().st_mode & 0o077: raise ValueError('Credential file must be private (chmod600)')
        secret = path.read_text().strip()
    if not secret: secret = getpass.getpass('OpenRouter credential (hidden, memory only): ').strip()
    try:
        collect(smoke=True, secret=secret)
        collect(secret=secret)
        collect(replay=True)
        save(OUT/'host_score_passed.json',dict(passed=True, new_score=True,
            score_protocol_sha256=sha(OUT/'score_protocol.json'), credential_persisted=False))
    finally:
        secret = ''


if __name__ == '__main__': main()
