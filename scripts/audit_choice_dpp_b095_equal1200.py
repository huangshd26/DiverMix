"""Independent beta.95/equal objective, weights, source, score and reference-RNG audit."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import struct
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/choice_dpp_b095_equal1200_crn'
SOURCE = ROOT/'reports/jev_choice_mixture1200'
EQUAL = ROOT/'reports/choice_dpp_r16_equal1200'
NORM = ROOT/'reports/choice_dpp_r16_prob1200'
PARAM = ROOT/'reports/parameter_dpp_v1'
FLOOR = ROOT/'reports/parameter_dpp_quality_floor_v1'
METHOD = 'jev_choice_dpp_r16_e1_b095_equal_crn'
EQUAL_METHOD = 'jev_choice_dpp_r16_e1_equal'
NORM_METHOD = 'jev_choice_dpp_r16_e1_prob'


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path):
    with Path(path).open() as stream: return [json.loads(line) for line in stream if line.strip()]
def objective(L, S):
    if not S: return 0.
    sign, value = np.linalg.slogdet(L[np.ix_(S, S)])
    return float(value) if sign > 0 else -math.inf


def audit(final=False):
    p = read(OUT/'protocol.json'); assert (p['rho'], p['eta'], p['beta']) == (16., 1., .95)
    for name, value in p['source_sha256'].items(): assert sha(ROOT/name) == value, name
    for name, value in p['files'].items(): assert sha(OUT/name) == value, name
    for name, value in read(OUT/'previous_manifest.json')['files'].items(): assert sha(ROOT/name) == value, name
    K = np.load(PARAM/'parameter_kernel.npy'); registry = read(PARAM/'adapter_registry.json')
    choices = read(OUT/'choices.json'); mixtures = read(OUT/'mixtures.json'); offline = read(FLOOR/'selections/beta_0_95.json')
    mapping = read(OUT/'mapping.json'); reference = read(OUT/'reference_rng.json'); oldmix = read(EQUAL/'mixtures.json')
    assert (OUT/'requests.json').read_bytes() == (SOURCE/'requests.json').read_bytes()
    assert (OUT/'mapping.json').read_bytes() == (SOURCE/'mapping.json').read_bytes()
    checks = 0; maximum = -math.inf; reference_count = 0; cumulative = 0; same_sets = 0
    for task in p['datasets']:
        old_records = rows(EQUAL/EQUAL_METHOD/task/'records.jsonl')
        for i, (rid, row) in enumerate(zip(mapping[task], old_records)):
            ref = reference['requests'][rid]
            assert ref['task'] == task and ref['index'] == row['index'] == i
            assert ref['start_offset'] == 4*cumulative and ref['seed'] == 0
            assert ref['reference_generated_tokens'] == row['generated_tokens'] == len(row['output_tokens'])
            cumulative += row['generated_tokens']; reference_count += 1
        assert reference['boundary_offsets'][task] == 4*cumulative
    for rid, r in mixtures.items():
        c = r['candidates']; probs = np.array([choices[rid][registry[i]['expert_id']] for i in c])
        assert set(c) == {i for i, e in enumerate(registry) if choices[rid][e['expert_id']] > 0}
        q = np.sqrt(16*(.05+.95*probs/probs.max())); L = q[:, None]*K[np.ix_(c, c)]*q[None, :]
        S = r['refined']['selected']; value = objective(L, S)
        assert abs(value-r['logdet']) < 1e-8 and value >= r['greedy']['logdet']-1e-8
        assert sorted(c[i] for i in S) == r['indices'] == offline[rid]['indices']
        assert r['beta'] == .95 and r['weights'] == [1/len(S)]*len(S)
        assert r['conditional_choice_weights'] == offline[rid]['weights']
        assert abs(math.fsum(r['weights'])-1) < 1e-12
        same_sets += r['indices'] == oldmix[rid]['indices']
        outside = [i for i in range(len(c)) if i not in S]
        candidates = [S+[i] for i in outside]+[[i for i in S if i != removed] for removed in S]
        candidates += [[i for i in S if i != removed]+[added] for removed in S for added in outside]
        for T in candidates:
            gain = objective(L, T)-value; assert gain <= 1e-8
            checks += 1; maximum = max(maximum, gain)
    assert len(mixtures) == reference_count == 1200
    result = dict(passed=True, requests=1200, rho=16, eta=1, beta=.95,
        offline_selection_matches=1200, actual_weights_equal=True, reference_rng_entries_verified=reference_count,
        same_selection_controls=same_sets, independent_neighbor_checks=checks, maximum_remaining_gain=maximum,
        original_sources_unchanged=True, final=final, api_calls=0,
        auditor_sha256=sha(Path(__file__)), protocol_sha256=sha(OUT/'protocol.json'))
    if final:
        import torch
        from jev_replaced20_scoring import score
        summary = read(OUT/'summary.json'); assert summary['complete'] and read(OUT/'completion_audit.json')['passed']
        count = 0; controls = 0; recomputed = {}; offsets = 0
        for method in p['comparison_methods']:
            root = OUT if method == METHOD else EQUAL if method == EQUAL_METHOD else NORM if method == NORM_METHOD else SOURCE
            families = collections.defaultdict(list)
            for task in p['datasets']:
                gold = rows(ROOT/p['data_root']/Path(*task.split('.', 1))/'test.jsonl'); records = rows(root/method/task/'records.jsonl')
                assert len(gold) == len(records) == 50
                reference_records = rows(EQUAL/EQUAL_METHOD/task/'records.jsonl')
                values = []
                for i, (row, g) in enumerate(zip(records, gold)):
                    value = float(score(row['prediction'], g['completion'], task)['primary'])
                    assert value == row['score']; values.append(value); count += 1
                    if method == METHOD:
                        rid = mapping[task][i]; ref = reference['requests'][rid]
                        assert row['weights'] == [1/len(row['indices'])]*len(row['indices'])
                        assert row['rng_start_offset'] == ref['start_offset']
                        assert row['rng_end_offset'] == ref['start_offset']+4*len(row['output_tokens'])
                        assert row['rng_seed'] == 0 and row['rng_reference_method'] == EQUAL_METHOD
                        offsets += 1
                        if row['indices'] == oldmix[rid]['indices']:
                            assert row['output_tokens'] == reference_records[i]['output_tokens']; controls += 1
                families[p['families'][task]].append(sum(values)/50)
                if method in [METHOD, EQUAL_METHOD]:
                    state = torch.load(root/method/task/'end_state.pt', map_location='cpu', weights_only=True)
                    seed, offset = struct.unpack('<QQ', bytes(state['cuda_rng'].tolist()))
                    expected = records[-1]['rng_end_offset'] if method == METHOD else reference['boundary_offsets'][task]
                    assert (seed, offset) == (0, expected)
                    assert state['cpu_rng'].tolist() == reference['cpu_rng_state']
            f = {name: sum(v)/len(v) for name, v in families.items()}
            totals = dict(macro=sum(f.values())/20, same_source=sum(v for name, v in f.items() if not name.startswith('bbh.'))/12,
                          bbh=sum(v for name, v in f.items() if name.startswith('bbh.'))/8)
            for key, value in totals.items(): assert abs(value-summary['totals'][method][key]) < 1e-12
            recomputed[method] = totals
        assert count == 9600 and controls == same_sets and offsets == 1200
        result.update(records_independently_rescored=count, rng_start_offsets_verified=offsets,
            same_selection_token_controls_passed=controls, recomputed_macro20_source12_bbh8=recomputed)
    target = OUT/('independent_completion_audit.json' if final else 'independent_preflight_audit.json')
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--final', action='store_true'); args = ap.parse_args(); audit(args.final)
