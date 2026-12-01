"""Prepare cached Choice+DPP locally; explicitly score/replay in a fresh namespace.

Default phase is prepare (no API, no GPU, no generation). Score and replay
produce routing decisions only; model generation remains a separate step.
"""
import argparse
import fcntl
import getpass
from importlib.metadata import version
import json
import os
from pathlib import Path
import statistics

import numpy as np

from jev_dpp_score_router import DPPScoreRouter, VERSION
from jev_dpp_score_composition import decision_weights
from jev_semantic_router import atomic, digest, file_sha, RUBRIC_EN, SCORE_EN, COMMON_RULES_EN

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    'scripts/run_jev_dpp_score.py', 'scripts/jev_dpp_score_router.py',
    'scripts/jev_dpp_score_composition.py', 'scripts/parameter_dpp_quality_floor.py',
    'scripts/parameter_dpp.py', 'scripts/parameter_dpp_refinement.py',
    'scripts/jev_semantic_router.py', 'scripts/jev_semantic_backend.py',
    'tests/test_jev_dpp_score.py',
]


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_inputs(config):
    require(config['algorithm'] == VERSION, 'Unsupported algorithm')
    require((config['rho'], config['eta'], config['beta']) == (16., 1., .95),
            'Use a new implementation for different frozen DPP settings')
    require(config['score'] == dict(
        rubric='original conditional responsibility 0..4',
        normalization='s_i / sum_selected(s)', zero='keep DPP member with coefficient zero',
        all_zero='same-set equal fallback', noul=False, deletion_rescoring=False),
        'Score policy differs from implementation')
    require(config['long_context'] is True and config['provider'] == 'OpenRouter'
            and config['base_url'] == 'https://openrouter.ai/api', 'Unsupported transport')
    choice_root = ROOT/config['choice_root']
    param_root = ROOT/config['parameter_root']
    equal_root = ROOT/config['equal_reference_root']
    manifest = {}

    def pin(path, expected=None):
        actual = file_sha(path)
        require(expected is None or actual == expected, 'Frozen source changed: '+str(path))
        manifest[str(path.relative_to(ROOT))] = actual

    fixed = read(choice_root/'choice_fixed_version.json')
    pin(choice_root/'choice_fixed_version.json')
    for name, value in fixed['files'].items():
        pin(choice_root/name, value)
    registry = read(param_root/'adapter_registry.json')
    param_protocol = read(param_root/'protocol.json')
    pin(param_root/'protocol.json')
    pin(param_root/'adapter_registry.json', param_protocol['files']['adapter_registry.json'])
    kernel_meta = read(param_root/'parameter_kernel_meta.json')
    pin(param_root/'parameter_kernel_meta.json')
    pin(param_root/'kernel_validation.json')
    validation = read(param_root/'kernel_validation.json')
    require(validation['passed'] and kernel_meta['kernel_sha256'] == validation['kernel_sha256'],
            'Missing independent Kernel audit')
    pin(param_root/'parameter_kernel.npy', kernel_meta['kernel_sha256'])
    ids = [row['expert_id'] for row in registry]
    require(len(ids) == len(set(ids)) == 193 and ids == kernel_meta['adapter_ids'], 'Kernel ID order mismatch')
    require([row['local_index'] for row in registry] == list(range(193)), 'Runtime index order mismatch')
    pool_path = ROOT/'reports/logo193_12family_bbh8/pool.json'
    pool = read(pool_path)['experts']
    require(ids == [row['expert_id'] for row in pool], 'Pool ID order mismatch')
    for row, original in zip(registry, pool):
        require(all(row[k] == original[k] for k in ['asset_id', 'asset_sha256', 'config_sha256']),
                'Pool asset identity mismatch')
    pin(pool_path)
    equal_protocol = read(equal_root/'protocol.json')
    pin(equal_root/'protocol.json')
    for name in ['mixtures.json', 'choices.json', 'requests.json']:
        pin(equal_root/name, equal_protocol['files'][name])
    pin(equal_root/'completion_audit.json')
    require(read(equal_root/'completion_audit.json')['passed'], 'Equal reference audit failed')
    requests = read(choice_root/'requests.json')
    require(requests == read(equal_root/'requests.json'), 'Original request bytes/order changed')
    require(len(requests) == 1200 and len({r['request_id'] for r in requests}) == 1200,
            'Expected the frozen 1200 unique requests')
    for item in requests:
        require(set(item) == {'request_id', 'request'} and item['request'].strip(), 'Unexpected online fields')
        require(item['request_id'].isalnum(), 'Unsafe request ID')
    choices = {}
    for line in (choice_root/'rankings.jsonl').read_text().splitlines():
        row = json.loads(line)
        require(row['request_id'] not in choices, 'Duplicate Choice request')
        values = {v['expert_id']: v['probability'] for v in row['ranked']}
        require(len(row['ranked']) == len(values) == 193 and set(values) == set(ids), 'Incomplete Choice')
        choices[row['request_id']] = values
    require(choices == read(equal_root/'choices.json'), 'Choice probabilities differ from equal control')
    cards = read(choice_root/'choice_cards.json')
    metadata = dict(pool_sha256=file_sha(pool_path), cards_sha256=file_sha(choice_root/'choice_cards.json'),
                    kernel_sha256=kernel_meta['kernel_sha256'],
                    local_indices={row['expert_id']: row['local_index'] for row in registry})
    return requests, choices, cards, np.load(param_root/'parameter_kernel.npy', allow_pickle=False), ids, metadata, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/jev_dpp_score.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--phase', choices=['prepare', 'score', 'replay'], default='prepare')
    parser.add_argument('--request-id', action='append', help='Optional explicit subset; otherwise all 1200')
    args = parser.parse_args()
    config = read(args.config)
    requests, choices, cards, kernel, ids, metadata, manifest = load_inputs(config)
    if args.request_id:
        requested = set(args.request_id)
        require(requested <= {r['request_id'] for r in requests}, 'Unknown request ID')
        requests = [r for r in requests if r['request_id'] in requested]
    out = args.out.resolve()
    # Never write into a historical report or any directory above its inputs.
    for name in ['choice_root', 'parameter_root', 'equal_reference_root']:
        source = (ROOT/config[name]).resolve()
        require(out != source and source not in out.parents and out not in source.parents,
                'Output must be separate from frozen source directories')
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = dict(
        algorithm=VERSION, config=config, config_sha256=file_sha(args.config),
        requests_sha256=digest(requests), requests=len(requests), pool=metadata,
        sources=manifest, code_sha256={name: file_sha(ROOT/name) for name in SOURCES},
        score_instructions=COMMON_RULES_EN+SCORE_EN, score_criteria=RUBRIC_EN,
        generation='not performed by this routing entrypoint',
        score_status='unmeasured; equal56.50% is a historical control, not this method',
    )
    if (out/'protocol.json').exists():
        require(read(out/'protocol.json') == protocol, 'Frozen run changed; use a new output directory')
    else:
        require(not any(p.name != 'run.lock' for p in out.iterdir()), 'Output directory must be new')
        atomic(out/'protocol.json', protocol)
        atomic(out/'requests.json', requests)
        (out/'config.json').write_bytes(args.config.read_bytes())
        for name in SOURCES:
            dest = out/'code'/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((ROOT/name).read_bytes())
    router = DPPScoreRouter(None, cards, kernel, ids)
    reference = read(ROOT/config['equal_reference_root']/'mixtures.json')
    selections = {}
    for item in requests:
        rid = item['request_id']
        result = router.select(choices[rid])
        for key in ['indices', 'expert_ids', 'k', 'candidates']:
            require(result[key] == reference[rid][key], 'DPP set differs from equal control: '+rid)
        require(np.isclose(result['logdet'], reference[rid]['logdet'], rtol=1e-10, atol=1e-9),
                'DPP objective differs from equal control')
        selections[rid] = result
    if (out/'selections.json').exists():
        require(read(out/'selections.json') == selections, 'Prepared selections changed')
    else:
        atomic(out/'selections.json', selections)
    ks = [r['k'] for r in selections.values()]
    atomic(out/'preparation_audit.json', dict(
        passed=True, requests=len(requests), all_selected_sets_match_equal_control=True,
        k_mean=statistics.mean(ks), k_min=min(ks), k_max=max(ks),
        api_calls_this_preparation=0, generations=0, score_quality_measured=False,
        protocol_sha256=file_sha(out/'protocol.json'), selections_sha256=file_sha(out/'selections.json')))
    if args.phase == 'prepare':
        print(json.dumps(dict(status='prepared', requests=len(requests), k_mean=statistics.mean(ks),
                              api_calls=0, generations=0, out=str(out))))
        return 0

    # Online dependencies and credentials are accessed only in explicit score/replay phases.
    from jev_semantic_backend import ContextBudget, JevBackend
    replay = args.phase == 'replay'
    environment = dict(sdk_version=version('typesafe-sdk'), tokenizer_version=version('tokenizers'),
                       tokenizer_sha256=file_sha(ROOT/'models/Llama-3.1-8B/tokenizer.json'),
                       timeout_seconds=45, automatic_retries=0, score_questions_per_batch_max=16,
                       context_estimator='2x local Llama proxy tokens +2048; not exact Jev count')
    if (out/'score_environment.json').exists():
        require(read(out/'score_environment.json') == environment, 'Score runtime changed')
    else:
        require(not replay, 'Replay requires an existing Score environment')
        atomic(out/'score_environment.json', environment)
    key = '' if replay else (os.environ.get('OPENROUTER_API_KEY') or getpass.getpass('OpenRouter key (hidden): ')).strip()
    require(replay or bool(key), 'Missing API credential')
    client = None
    if not replay:
        from typesafe_sdk import TypeSafeClient, RetryPolicy
        client = TypeSafeClient(api_key=key, base_url=config['base_url'], model=config['model'],
                               timeout=45, retry=RetryPolicy(max_retries=0))
    completed = []
    try:
        backend = JevBackend(client, out/'calls', digest(dict(protocol=protocol, environment=environment)),
                             ContextBudget(ROOT/'models/Llama-3.1-8B/tokenizer.json'), key, replay)
        router = DPPScoreRouter(backend, cards, kernel, ids)
        for item in requests:
            rid = item['request_id']
            if (out/'stop_requested.json').exists():
                raise RuntimeError('Own routing stop requested')
            decision = router.route(item['request'], choices[rid])
            require(decision['dpp'] == selections[rid], 'Score changed the prepared selection')
            decision.update(request_id=rid, actual_model=backend.actual_model,
                            protocol_sha256=file_sha(out/'protocol.json'),
                            **{k: metadata[k] for k in ['pool_sha256', 'cards_sha256', 'kernel_sha256']})
            decision_weights(decision, metadata)
            path = out/'decisions'/(rid+'.json')
            if path.exists():
                require(read(path) == decision, 'Replay decision changed')
            else:
                require(not replay, 'Missing saved decision for strict replay')
                atomic(path, decision)
            completed.append(rid)
            atomic(out/'status.json', dict(status='routing_in_progress', completed=len(completed),
                                           expected=len(requests), **backend.stats()))
            print('SCORE', len(completed), '/', len(requests), rid, 'k=', decision['k'], flush=True)
        atomic(out/'status.json', dict(status='routing_complete', completed=len(completed),
                                       expected=len(requests), generations=0,
                                       score_quality_measured=False, **backend.stats()))
        if replay:
            atomic(out/'replay_check.json', dict(passed=True, requests=len(completed), api_calls_this_invocation=0))
    except Exception as exc:
        message = str(exc).replace(key, '[REDACTED]') if key else str(exc)
        atomic(out/'status.json', dict(status='error', completed=len(completed),
                                       error_type=type(exc).__name__, error=message))
        raise RuntimeError(message) from None
    finally:
        if client:
            client.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
