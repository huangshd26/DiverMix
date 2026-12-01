"""Independent raw Score -> coefficient audit and 13200-record final rescore."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/choice_dpp_b095_fit_score1200_gpu0_crn'
EQUAL = ROOT/'reports/choice_dpp_b095_equal1200_crn'
METHOD = 'jev_choice_dpp_r16_e1_b095_fit_score_crn'
EQUAL_METHOD = 'jev_choice_dpp_r16_e1_b095_equal_crn'


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def rows(path):
    with path.open() as stream: return [json.loads(line) for line in stream if line.strip()]
def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def audit(final=False):
    p = read(OUT/'protocol.json')
    assert (p['rho'], p['eta'], p['beta'], p['physical_gpu']) == (16., 1., .95, 0)
    for name, value in p['source_sha256'].items(): assert sha(ROOT/name) == value, name
    for name, value in p['files'].items(): assert sha(OUT/name) == value, name
    for name, value in read(OUT/'previous_manifest.json')['files'].items(): assert sha(ROOT/name) == value, name
    imported = read(OUT/'routing_import.json'); assert imported['passed']
    for name, value in imported['files'].items(): assert sha(ROOT/name) == value, name
    manifest = read(OUT/'routing_manifest.json'); mix = read(OUT/'mixtures.json')
    assert sha(OUT/'mixtures.json') == manifest['mixtures_sha256'] == read(OUT/'routing_audit.json')['mixtures_sha256']
    requests = read(OUT/'requests.json'); cards = read(OUT/'cards.json'); selections = read(OUT/'selections.json')
    env = read(OUT/'api_environment.json'); controls = read(EQUAL/'mixtures.json')
    model_ids = set(); questions_checked = 0; batches_checked = 0; zeros = 0; all_zero = 0
    for req in requests:
        rid = req['request_id']; selected = selections[rid]['expert_ids']
        dpath = OUT/'decisions'/(rid+'.json'); d = read(dpath); m = mix[rid]
        assert sha(dpath) == manifest['decisions'][rid] == m['decision_sha256']
        from jev_dpp_fit_score_router import RUBRIC_ID, VERSION
        assert d['rubric_id'] == p['rubric_id'] == RUBRIC_ID and d['algorithm_version'] == VERSION
        assert d['request_id'] == rid and d['request'] == req['request']
        assert d['protocol_sha256'] == p['score_source_protocol_sha256']
        assert d['selected_expert_ids'] == selected and d['k'] == len(selected)
        assert m['indices'] == selections[rid]['indices'] == controls[rid]['indices']
        assert m['expert_ids'] == selected and m['k'] == len(selected)
        scores = {}; namespace = canonical_digest(dict(protocol_sha256=p['score_source_protocol_sha256'], request_id=rid, environment=env))
        folder = OUT/'routing'/rid/'calls'
        for path in folder.glob('*.json'):
            if '.attempt-' in path.name or path.name == 'actual_model.json': continue
            r = read(path); assert r['phase'] == 'score' and r['namespace'] == namespace
            payload = r['payload']; state = payload['state']; q = payload['questions']; raw = r['response']
            assert path.stem == canonical_digest(dict(namespace=namespace, payload=payload))
            assert state == dict(request=req['request'], selected_experts=[cards[eid] for eid in selected])
            assert 1 <= len(q) <= 16 and set(q) == set(raw['answers'])
            model_ids.add(raw['model']); assert raw['model'] == d['actual_model']
            for name, question in q.items():
                assert question['type'] == 'score' and question['criteria'] == p['score_criteria']
                eid = name.removeprefix('fit_'); assert eid in selected and eid not in scores
                from jev_semantic_router import COMMON_RULES_EN
                from jev_dpp_fit_score_router import SCORE_EN
                assert question['instructions'] == COMMON_RULES_EN+f'The target expert is {eid}; its card is in selected_experts. '+SCORE_EN
                answer = raw['answers'][name]; value = answer['score']
                assert answer['type'] == 'score' and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 4
                probs = answer['probabilities']; assert set(probs) == {str(i) for i in range(5)}
                assert all(math.isfinite(v) and 0 <= v <= 1 for v in probs.values())
                assert abs(sum(probs.values())-1) <= .05+1e-12
                assert math.isfinite(answer['confidence']) and 0 <= answer['confidence'] <= 1
                scores[eid] = value; questions_checked += 1
            batches_checked += 1
        assert set(scores) == set(selected) and scores == d['scores'] == m['scores']
        total = math.fsum(scores.values())
        expected = [scores[eid]/total if total else 1/len(selected) for eid in selected]
        fallback = None if total else 'all_scores_zero_equal'
        assert m['weights'] == expected == [d['weights'][eid] for eid in selected]
        assert math.isclose(math.fsum(expected), 1., abs_tol=1e-12)
        assert d['weight_fallback_reason'] == m['weight_fallback_reason'] == fallback
        assert d['nonzero_weight_k'] == m['nonzero_weight_k'] == sum(v > 0 for v in expected)
        zeros += sum(v == 0 for v in expected); all_zero += not bool(total)
    assert model_ids == set(p['expected_actual_models']) and len(mix) == len(requests) == 1200
    result = dict(passed=True, final=final, requests=1200, raw_score_batches_checked=batches_checked,
        raw_score_questions_checked=questions_checked, unchanged_dpp_selections=1200,
        score_normalization_and_actual_weights_verified=1200, zero_coefficients=zeros,
        all_zero_fallbacks=all_zero, actual_models=sorted(model_ids),
        protocol_sha256=sha(OUT/'protocol.json'), auditor_sha256=sha(Path(__file__)),
        independent_audit_api_calls=0)
    if final:
        import struct
        import torch
        from transformers import AutoTokenizer
        from jev_replaced20_scoring import score
        summary = read(OUT/'summary.json'); assert summary['complete']
        token = AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B', local_files_only=True)
        mapping = read(OUT/'mapping.json'); reference = read(OUT/'reference_rng.json')
        count = 0; matched = 0; offsets = 0; recomputed = {}
        for method in p['comparison_methods']:
            if method == METHOD: root = OUT
            elif method == 'jev_choice_dpp_r16_e1_b095_score_crn': root = ROOT/'reports/choice_dpp_b095_score1200_gpu1_crn'
            elif method == 'jev_choice_dpp_r16_e1_b095_equal_unitnorm_crn': root = ROOT/'reports/choice_dpp_b095_equal_unitnorm1200_crn'
            elif method == EQUAL_METHOD: root = EQUAL
            elif method == 'jev_choice_dpp_r16_e1_equal': root = ROOT/'reports/choice_dpp_r16_equal1200'
            elif method == 'jev_choice_dpp_r16_e1_prob': root = ROOT/'reports/choice_dpp_r16_prob1200'
            else: root = ROOT/'reports/jev_choice_mixture1200'
            families = collections.defaultdict(list)
            for task in p['datasets']:
                data = rows(ROOT/p['data_root']/Path(*task.split('.', 1))/'test.jsonl')
                records = rows(root/method/task/'records.jsonl'); equal_records = rows(EQUAL/EQUAL_METHOD/task/'records.jsonl')
                assert len(data) == len(records) == 50; values = []
                for i, (row, gold) in enumerate(zip(records, data)):
                    decoded = token.decode(row['output_tokens'], skip_special_tokens=True).strip()
                    scoring = score(decoded, gold['completion'], task)
                    assert row['prediction'] == scoring['scored_text'] and row['score'] == scoring['primary']
                    values.append(float(scoring['primary'])); count += 1
                    if method == METHOD:
                        rid = mapping[task][i]; r = reference['requests'][rid]
                        assert row['indices'] == mix[rid]['indices'] and row['weights'] == mix[rid]['weights']
                        assert row['rng_start_offset'] == r['start_offset'] and row['rng_seed'] == 0
                        assert row['rng_end_offset'] == r['start_offset']+4*len(row['output_tokens'])
                        offsets += 1
                        if row['indices'] == controls[rid]['indices'] and row['weights'] == controls[rid]['weights']:
                            assert row['output_tokens'] == equal_records[i]['output_tokens']; matched += 1
                families[p['families'][task]].append(sum(values)/50)
                if method == METHOD:
                    state = torch.load(root/method/task/'end_state.pt', map_location='cpu', weights_only=True)
                    assert struct.unpack('<QQ', bytes(state['cuda_rng'].tolist())) == (0, records[-1]['rng_end_offset'])
                    assert state['cpu_rng'].tolist() == reference['cpu_rng_state']
            f = {name: sum(v)/len(v) for name, v in families.items()}
            totals = dict(macro=sum(f.values())/20,
                same_source=sum(v for name, v in f.items() if not name.startswith('bbh.'))/12,
                bbh=sum(v for name, v in f.items() if name.startswith('bbh.'))/8)
            for key, value in totals.items(): assert abs(value-summary['totals'][method][key]) < 1e-12
            recomputed[method] = totals
        assert count == 13200 and offsets == 1200
        assert matched == summary['weight_diagnostics']['same_operator_controls']
        result.update(records_independently_decoded_rescored=count, rng_start_offsets_verified=offsets,
            same_operator_controls_identical_tokens=matched, recomputed_macro20_source12_bbh8=recomputed)
    target = OUT/('independent_completion_audit.json' if final else 'independent_routing_audit.json')
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--final', action='store_true'); a = ap.parse_args(); audit(a.final)
