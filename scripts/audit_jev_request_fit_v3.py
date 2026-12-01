"""Offline payload/evidence audit; no API client, no model, no new quality score."""
import collections
import csv
import json
from pathlib import Path

from jev_dpp_request_fit_router import VERSION, RUBRIC_ID, prepare_score_inputs
from jev_request_contract import FIELDS, validate_request_contract
from jev_semantic_router import atomic, digest, file_sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/jev_request_fit_score_v3_preparation'
REQUESTS = 'reports/choice_dpp_b095_equal1200_crn/requests.json'
SELECTIONS = 'reports/choice_dpp_b095_equal1200_crn/mixtures.json'
CARDS = 'reports/choice_dpp_b095_score1200_gpu1_crn/cards.json'
NEW = ['scripts/jev_request_contract.py', 'scripts/jev_dpp_request_fit_router.py',
       'scripts/audit_jev_request_fit_v3.py', 'configs/jev_request_fit_score_v3.json',
       'tests/test_jev_request_fit_v3.py', 'docs/jev_request_fit_score_v3.md']


def read(name): return json.loads((ROOT/name).read_text())


def main():
    if (OUT/'audit.json').exists():
        raise RuntimeError('Preparation already audited; use a new output version for changes')
    previous = read('reports/jev_request_fit_score_redesign/design_manifest.json')
    protected = dict(previous['source_sha256'], **previous['outputs_sha256'])
    for name, expected in protected.items():
        assert file_sha(ROOT/name) == expected, ('Earlier source/design changed', name)
    for name in (REQUESTS, SELECTIONS, CARDS, 'scripts/jev_dpp_score_router.py',
                 'scripts/jev_dpp_score_composition.py', 'scripts/jev_semantic_backend.py',
                 'scripts/logo_bf16_runtime.py'):
        protected[name] = file_sha(ROOT/name)
    requests, selections, cards = read(REQUESTS), read(SELECTIONS), read(CARDS)
    assert len(requests) == len(selections) == 1200 and len(cards) == 193
    assert set(selections) == {r['request_id'] for r in requests}
    counts = {field: collections.Counter() for field in FIELDS}
    contracts, manifest, examples = {}, [], []
    for index, row in enumerate(requests):
        assert set(row) == {'request_id', 'request'}
        rid, request = row['request_id'], row['request']
        members = selections[rid]['expert_ids']
        assert selections[rid]['k'] == len(members)
        contract, calls = prepare_score_inputs(request, members, cards)
        validate_request_contract(request, contract)
        contracts[rid] = contract
        for field, entry in contract['fields'].items():
            counts[field][entry['status']] += 1
            # Independent evidence check, separate from the schema validator.
            for span in entry['evidence']:
                assert request[span['start']:span['end']] == span['text']
        _, reversed_calls = prepare_score_inputs(request, list(reversed(members)), cards)
        assert calls == reversed_calls
        _, single = prepare_score_inputs(request, [members[0]], cards)
        assert calls[members[0]] == single[members[0]]
        for eid, payload in calls.items():
            state = payload['state']
            assert set(state) == {'request', 'request_contract', 'target_expert'}
            assert state['request'] == request and state['request_contract'] == contract
            assert state['target_expert'] == dict(expert_id=eid, description=cards[eid]['description'])
            assert len(payload['questions']) == 1
            manifest.append(dict(request_id=rid, expert_id=eid,
                contract_sha256=digest(contract), payload_sha256=digest(payload)))
        if index == 0 or rid in {'8911d919529ac2b824cb819c', '8e81fe3661b9b29372efab65',
                                'a20d1bf399585b567b396e6f', '9ae4024668aaeab59e622737'}:
            examples.append(dict(request_id=rid, original_request=request,
                                 contract=contract, example_payload=calls[members[0]]))
    assert len(manifest) == 16891
    OUT.mkdir(parents=True, exist_ok=True)
    atomic(OUT/'contracts.json', contracts)
    atomic(OUT/'examples.json', examples)
    with (OUT/'payload_manifest.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader(); writer.writerows(manifest)
    summary = dict(status='offline_preparation_only', method=VERSION, rubric_id=RUBRIC_ID,
        requests=len(requests), adapters=len(cards), prepared_score_payloads=len(manifest),
        field_status_counts={field: dict(count) for field, count in counts.items()},
        new_api_calls=0, new_generations=0, measured_quality=None,
        prospective_uncached_calls=16891,
        old_full_set_successful_batches=1648,
        caveats=['Local extraction is conservative, not complete semantic decomposition.',
                 'Payload isolation and evidence checks do not prove model grading quality.',
                 'Single-target calls repeat request/instructions; cost needs actual token accounting.',
                 'All historical 1200 requests have been used before; not an independent holdout.'])
    atomic(OUT/'summary.json', summary)
    for name, expected in protected.items():
        assert file_sha(ROOT/name) == expected, ('Protected input changed', name)
    outputs = ['contracts.json', 'examples.json', 'payload_manifest.csv', 'summary.json', 'tests.log']
    audit = dict(passed=True, scope='offline syntax, evidence and payloads only',
        checks=dict(all_1200_requests=True, all_16891_targets=True,
            original_requests_preserved=True, evidence_spans_exact=True,
            shared_contract=True, single_target_per_call=True,
            target_payload_independent_of_candidate_order_and_presence=True,
            old_sources_results_and_design_unchanged=True),
        protected_sha256=protected,
        implementation_sha256={name: file_sha(ROOT/name) for name in NEW},
        outputs_sha256={name: file_sha(OUT/name) for name in outputs},
        new_api_calls=0, new_generations=0)
    atomic(OUT/'audit.json', audit)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
