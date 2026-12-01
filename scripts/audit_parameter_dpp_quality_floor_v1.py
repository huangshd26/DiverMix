"""Independent direct-formula and determinant audit; never reads generation labels."""
import itertools
import json
import math
from pathlib import Path
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/parameter_dpp_quality_floor_v1'
PARAM = ROOT/'reports/parameter_dpp_v1'
PREVIOUS = ROOT/'reports/choice_dpp_r16_prob1200'


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def objective(L, S):
    if not S: return 0.
    sign, value = np.linalg.slogdet(L[np.ix_(S, S)])
    return float(value) if sign > 0 else -math.inf


def audit():
    p = read(OUT/'protocol.json'); summary = read(OUT/'selection_summary.json')
    assert p['rho'] == 16 and p['eta'] == 1 and summary['selection_complete']
    for name, value in p['source_sha256'].items(): assert sha(ROOT/name) == value, name
    K = np.load(PARAM/'parameter_kernel.npy')
    choices = read(PARAM/'choices.json'); registry = read(PARAM/'adapter_registry.json')
    ids = [r['expert_id'] for r in registry]; old = read(PREVIOUS/'mixtures.json')
    small = sorted(rid for rid, probs in choices.items() if sum(v > 0 for v in probs.values()) <= 8)[:8]
    assert len(small) == 8
    checked = 0; configs = []
    for beta, stats in zip(p['betas'], summary['results']):
        name = 'selections/beta_'+str(beta).replace('.', '_')+'.json'
        assert sha(OUT/name) == summary['selection_sha256'][name]
        selections = read(OUT/name); assert set(selections) == set(choices)
        neighbors = 0; max_gain = -math.inf; full_certificates = 0; exact = []; prior = 0; geometry = 0
        for rid, r in selections.items():
            c = sorted([i for i, e in enumerate(ids) if choices[rid][e] > 0], key=lambda i: ids[i])
            assert r['candidates'] == c and r['beta'] == beta
            probs = np.array([choices[rid][ids[i]] for i in c])
            q2 = 16*((1-beta)+beta*probs/probs.max())
            assert np.allclose(q2, r['quality_squared'], atol=1e-13, rtol=0)
            q = np.sqrt(q2); subK = K[np.ix_(c, c)]; L = q[:, None]*subK*q[None, :]
            S = r['refined']['selected']; value = objective(L, S)
            assert sorted(c[i] for i in S) == r['indices']
            assert r['expert_ids'] == [ids[i] for i in r['indices']]
            assert abs(value-r['logdet']) < 1e-8 and value >= r['greedy']['logdet']-1e-8
            assert r['k'] == len(S) and all(q2[i] > 1+1e-10 for i in S)
            mass = math.fsum(choices[rid][ids[i]] for i in r['indices'])
            assert r['selected_choice_mass'] == mass
            assert r['weights'] == [choices[rid][ids[i]]/mass for i in r['indices']]
            assert abs(math.fsum(r['weights'])-1) < 1e-12
            prior += int((q2 <= 1+1e-10).sum()); geometry += int((q2 > 1+1e-10).sum())-len(S)
            residuals = q2/np.diag(np.linalg.inv(subK))
            if float(residuals.min()) > 1+1e-10:
                full_certificates += 1; assert len(S) == len(c)
            if beta == 1.:
                assert r['indices'] == old[rid]['indices'] and r['weights'] == old[rid]['weights']
            if beta == 0.: assert len(S) == len(c)
            outside = [i for i in range(len(c)) if i not in S]
            candidates = [S+[i] for i in outside]+[[i for i in S if i != j] for j in S]
            candidates += [[i for i in S if i != j]+[a] for j in S for a in outside]
            for T in candidates:
                gain = objective(L, T)-value; assert gain <= 1e-8, (beta, rid, gain)
                neighbors += 1; max_gain = max(max_gain, gain)
            if rid in small:
                best = 0.; states = 1
                for n in range(1, len(c)+1):
                    for T in itertools.combinations(range(len(c)), n):
                        best = max(best, objective(L, list(T))); states += 1
                exact.append(dict(request_id=rid, n=len(c), subsets=states, objective_gap=max(0., best-value)))
            checked += 1
        assert prior == stats['prior_excluded'] and geometry == stats['geometry_excluded']
        assert full_certificates == stats['full_sets_globally_certified']
        configs.append(dict(beta=beta, independent_neighbor_checks=neighbors, maximum_remaining_gain=max_gain,
            full_sets_globally_certified=full_certificates, exact_small_instances=exact,
            exact_small_max_gap=max(r['objective_gap'] for r in exact)))
        print('INDEPENDENT AUDIT', beta, neighbors, flush=True)
    assert checked == 9600
    for name, value in p['source_sha256'].items(): assert sha(ROOT/name) == value, name
    result = dict(passed=True, selection_runs=checked, configurations=configs,
        independent_neighbor_checks=sum(r['independent_neighbor_checks'] for r in configs),
        original_kernel_choice_and_sources_unchanged=True, zero_probability_candidates_revived=0,
        beta1_legacy_matches=1200, beta0_full_candidate_sets=1200,
        quality_labels_used=False, model_generations=0, api_calls=0,
        protocol_sha256=sha(OUT/'protocol.json'), auditor_sha256=sha(Path(__file__)))
    (OUT/'completion_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    return result


if __name__ == '__main__': audit()
