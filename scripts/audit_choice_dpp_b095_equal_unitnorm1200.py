"""Independent full-adapter norms, coefficients, frozen membership and EM audit."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/choice_dpp_b095_equal_unitnorm1200_crn'
PARAM = ROOT/'reports/parameter_dpp_v1'
B095 = ROOT/'reports/choice_dpp_b095_equal1200_crn'
SCORE = ROOT/'reports/choice_dpp_b095_score1200_gpu1_crn'
EQUAL = ROOT/'reports/choice_dpp_r16_equal1200'
NORM = ROOT/'reports/choice_dpp_r16_prob1200'
SOURCE = ROOT/'reports/jev_choice_mixture1200'
METHOD = 'jev_choice_dpp_r16_e1_b095_equal_unitnorm_crn'
B095_METHOD = 'jev_choice_dpp_r16_e1_b095_equal_crn'
SCORE_METHOD = 'jev_choice_dpp_r16_e1_b095_score_crn'
EQUAL_METHOD = 'jev_choice_dpp_r16_e1_equal'
NORM_METHOD = 'jev_choice_dpp_r16_e1_prob'


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def rows(path):
    with path.open() as stream: return [json.loads(line) for line in stream if line.strip()]
def location(method):
    return {METHOD: OUT, B095_METHOD: B095, SCORE_METHOD: SCORE,
            EQUAL_METHOD: EQUAL, NORM_METHOD: NORM}.get(method, SOURCE)


def audit(final=False):
    p = read(OUT/'protocol.json')
    assert (p['rho'], p['eta'], p['beta']) == (16., 1., .95)
    assert p['compensation'] is False and p['coefficient_sum_required_one'] is False
    for name, value in p['source_sha256'].items(): assert sha(ROOT/name) == value, name
    for name, value in p['files'].items(): assert sha(OUT/name) == value, name
    for name, value in read(OUT/'previous_manifest.json')['files'].items(): assert sha(ROOT/name) == value, name
    registry = read(PARAM/'adapter_registry.json'); norms = np.load(PARAM/'parameter_norms.npy')
    G = np.load(PARAM/'parameter_gram.npy'); K = np.load(PARAM/'parameter_kernel.npy')
    validation = read(PARAM/'kernel_validation.json')
    assert sha(PARAM/'parameter_norms.npy') == validation['norms_sha256']
    assert sha(PARAM/'parameter_gram.npy') == validation['gram_sha256']
    assert sha(PARAM/'parameter_kernel.npy') == validation['kernel_sha256']
    assert np.allclose(norms, np.sqrt(np.diag(G)), atol=1e-12, rtol=1e-12)
    assert np.allclose(K, G/norms[:, None]/norms[None, :], atol=1e-12, rtol=1e-12)
    by_id = read(OUT/'expert_norms.json'); mix = read(OUT/'mixtures.json')
    baseline = read(B095/'mixtures.json'); score_mix = read(SCORE/'mixtures.json')
    offline = read(ROOT/'reports/parameter_dpp_quality_floor_v1/selections/beta_0_95.json')
    for i, entry in enumerate(registry):
        assert entry['local_index'] == i and by_id[entry['expert_id']] == float(norms[i])
    sums = []
    for rid, m in mix.items():
        ix = m['indices']; k = len(ix); old = baseline[rid]
        assert k == m['k'] and k > 0
        assert ix == old['indices'] == score_mix[rid]['indices'] == offline[rid]['indices']
        assert m['expert_ids'] == [registry[i]['expert_id'] for i in ix]
        assert m['expert_norms'] == [float(norms[i]) for i in ix]
        expected = [1./k/float(norms[i]) for i in ix]
        assert m['weights'] == expected and m['equal_budget_weights'] == [1./k]*k
        assert all(math.isclose(w*n, 1./k, rel_tol=1e-14) for w, n in zip(expected, m['expert_norms']))
        assert m['refined'] == old['refined'] and m['greedy'] == old['greedy']
        assert m['quality_squared'] == old['quality_squared'] and m['candidates'] == old['candidates']
        assert m['logdet'] == old['logdet'] and m['weights'] != old['weights']
        sums.append(math.fsum(expected))
    mapping = read(OUT/'mapping.json'); reference = read(OUT/'reference_rng.json')
    assert (OUT/'requests.json').read_bytes() == (B095/'requests.json').read_bytes()
    assert (OUT/'mapping.json').read_bytes() == (B095/'mapping.json').read_bytes()
    assert (OUT/'reference_rng.json').read_bytes() == (B095/'reference_rng.json').read_bytes() == (SCORE/'reference_rng.json').read_bytes()
    cumulative = 0; count = 0
    for task in p['datasets']:
        old = rows(EQUAL/EQUAL_METHOD/task/'records.jsonl')
        for i, row in enumerate(old):
            rid = mapping[task][i]; ref = reference['requests'][rid]
            assert ref['task'] == task and ref['index'] == i and ref['seed'] == 0
            assert ref['start_offset'] == 4*cumulative
            assert ref['reference_generated_tokens'] == row['generated_tokens'] == len(row['output_tokens'])
            cumulative += row['generated_tokens']; count += 1
        assert reference['boundary_offsets'][task] == 4*cumulative
    assert count == len(mix) == 1200
    result = dict(passed=True, final=final, requests=1200, same_b095_equal_and_score_membership=1200,
        norm_definition='sqrt(diag(original_FP32_effective_update_Gram)); all64 modules',
        actual_coefficients='1/(k*n_i)', no_second_normalization=True, compensation=False,
        reference_rng_entries_verified=1200, coefficient_sum_min=min(sums), coefficient_sum_max=max(sums),
        api_calls=0, original_sources_unchanged=True, auditor_sha256=sha(Path(__file__)),
        protocol_sha256=sha(OUT/'protocol.json'))
    if final:
        import torch
        from transformers import AutoTokenizer
        from jev_replaced20_scoring import score
        tok = AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B', local_files_only=True)
        summary = read(OUT/'summary.json')
        assert summary['complete'] and read(OUT/'completion_audit.json')['passed']
        total = 0; offsets = 0; recomputed = {}
        for method in p['comparison_methods']:
            directory = location(method); protocol_hash = sha(directory/'protocol.json')
            families = collections.defaultdict(list); previous = None
            active = list(range(193)) if method.startswith('logo_') else []
            for task in p['datasets']:
                path = directory/method/task; meta = read(path/'complete.json')
                gold = rows(ROOT/p['data_root']/Path(*task.split('.', 1))/'test.jsonl')
                records = rows(path/'records.jsonl'); assert len(records) == len(gold) == 50
                assert meta['protocol_sha256'] == protocol_hash
                assert meta['records_sha256'] == sha(path/'records.jsonl') and meta['end_state_sha256'] == sha(path/'end_state.pt')
                assert meta['predecessor_end_state_sha256'] == previous; previous = meta['end_state_sha256']
                values = []
                for i, (row, g) in enumerate(zip(records, gold)):
                    rid = mapping[task][i]
                    assert row['index'] == i and row['probe_active' if method.startswith('logo_') else 'previous_active'] == active
                    text = tok.decode(row['output_tokens'], skip_special_tokens=True).strip()
                    scored = score(text, g['completion'], task)
                    assert row['prediction'] == scored['scored_text'] and row['score'] == scored['primary']
                    ids = np.asarray(tok.encode(g['context'], truncation=True, max_length=2048), dtype=np.int64)
                    assert len(ids) == row['input_tokens'] and hashlib.sha256(ids.tobytes()).hexdigest() == row['input_ids_sha256']
                    assert len(row['output_tokens']) == row['generated_tokens'] <= 256
                    if method == METHOD:
                        m = mix[rid]; assert row['indices'] == m['indices'] and row['weights'] == m['weights']
                        ref = reference['requests'][rid]
                        assert row['rng_start_offset'] == ref['start_offset'] and row['rng_seed'] == 0
                        assert row['rng_end_offset'] == ref['start_offset']+4*row['generated_tokens']
                        assert row['rng_reference_method'] == EQUAL_METHOD; offsets += 1
                    active = row['indices']; values.append(float(scored['primary'])); total += 1
                assert abs(sum(values)/50-meta['average']) < 1e-12
                families[p['families'][task]].append(sum(values)/50)
                state = torch.load(path/'end_state.pt', map_location='cpu', weights_only=True)
                assert state['method'] == method and state['active'] == active and state['protocol_sha256'] == protocol_hash
                if method in [METHOD, B095_METHOD, SCORE_METHOD, EQUAL_METHOD]:
                    seed, offset = struct.unpack('<QQ', bytes(state['cuda_rng'].tolist()))
                    expected = reference['boundary_offsets'][task] if method == EQUAL_METHOD else records[-1]['rng_end_offset']
                    assert (seed, offset) == (0, expected) and state['cpu_rng'].tolist() == reference['cpu_rng_state']
            f = {name: sum(v)/len(v) for name, v in families.items()}
            assert len(f) == 20
            totals = dict(macro=sum(f.values())/20,
                same_source=sum(v for name, v in f.items() if not name.startswith('bbh.'))/12,
                bbh=sum(v for name, v in f.items() if name.startswith('bbh.'))/8)
            for key, value in totals.items(): assert abs(value-summary['totals'][method][key]) < 1e-12
            recomputed[method] = totals
        assert total == 12000 and offsets == 1200
        result.update(records_independently_redecoded_rescored=total, rng_start_offsets_verified=offsets,
            recomputed_macro20_source12_bbh8=recomputed)
    target = OUT/('independent_completion_audit.json' if final else 'independent_preflight_audit.json')
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--final', action='store_true'); args = ap.parse_args(); audit(args.final)
