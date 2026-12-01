"""Development-only measurement protocol; never learns a router or invents EM.

The +/- probes transfer coefficient mass between highest/lowest scored members
around uniform. They measure a finite mixture contrast, not individual causal
skill. Production weighting remains Score -> softmax(T), without probe terms.
Generation must be performed separately using the frozen runtime and scorer.
"""
import collections
import math

from choice_dpp_score_softmax import coefficients
from jev_dpp_request_fit_v4 import CONFIG, VERSION, RUBRIC_ID, decision_weights
from jev_semantic_router import digest, finite


def build_jobs(decisions, partitions, families, metadata, cards, generation_protocol_sha256):
    """Only previously validated NEW v4 scores may enter this measurement."""
    if not isinstance(generation_protocol_sha256,str) or len(generation_protocol_sha256)!=64:
        raise ValueError('Pin the complete frozen generation/RNG/scoring protocol first')
    cfg = CONFIG['calibration']
    jobs, skipped = [], []
    for rid, d in sorted(decisions.items()):
        if rid not in partitions: raise ValueError('Missing original partition')
        if partitions[rid] != 'development':
            raise ValueError('Calibration accepts only the original development partition')
        decision_weights(d, metadata, cards)
        ids, scores = d['selected_expert_ids'], d['scores']
        k = len(ids); uniform = [1/k]*k
        arms = {'equal': uniform}
        for t in cfg['temperature_candidates']:
            arms['softmax_t'+str(t)] = coefficients(ids,scores,t)
        highest = max(range(k),key=lambda j:scores[ids[j]])
        lowest = min(range(k),key=lambda j:scores[ids[j]])
        if highest != lowest and scores[ids[highest]] > scores[ids[lowest]]:
            delta = cfg['probe_uniform_coefficient_fraction']/k
            for name, sign in [('probe_high',1),('probe_low',-1)]:
                w = list(uniform); w[highest] += sign*delta; w[lowest] -= sign*delta
                arms[name] = w
        else: skipped.append(rid)
        for seed in cfg['seeds']:
            for arm, weights in arms.items():
                job = dict(request_id=rid, request=d['request'], request_sha256=digest(d['request']),
                    seed=seed, arm=arm, expert_ids=list(ids), weights=weights,
                    score_version=VERSION, rubric_id=RUBRIC_ID, score_decision_sha256=digest(d),
                    generation_protocol_sha256=generation_protocol_sha256)
                job['job_id'] = digest(job)
                jobs.append(job)
    return dict(version='jev-v4-development-utility-protocol-v1', jobs=jobs,
        job_sha256=digest(jobs), families={rid:families[rid] for rid in decisions},
        partition='development', probe_ties_skipped=skipped,
        status='awaiting_real_generations_and_independent_quality_audit',
        interpretation='global T selection and finite high-vs-low mixture contrast; no per-expert utility identification')


def summarize_measurements(plan, records):
    """All paired records required; no partial comparisons or inferred labels."""
    jobs = plan['jobs']
    if plan['job_sha256'] != digest(jobs): raise ValueError('Calibration plan changed')
    if not jobs: raise ValueError('No new v4 development measurements')
    expected = {j['job_id']:j for j in jobs}
    if len(expected)!=len(jobs): raise ValueError('Duplicate jobs')
    if len(records)!=len(jobs) or {r['job_id'] for r in records} != set(expected):
        raise ValueError('Missing, duplicate or foreign calibration records')
    matched = {}; rng = {}
    for r in records:
        j = expected[r['job_id']]
        for field in ('request_id','seed','arm','request_sha256','expert_ids','weights','generation_protocol_sha256'):
            if r.get(field) != j[field]: raise ValueError('Record differs from frozen job: '+field)
        if r.get('independent_quality_audit_passed') is not True:
            raise ValueError('Require independently audited official quality, never Score as outcome')
        finite(r['em'],0,1)
        if r['em'] not in (0,1): raise ValueError('This protocol expects original binary EM')
        state = r.get('rng_start_sha256')
        if not isinstance(state,str) or len(state)!=64: raise ValueError('Missing actual initial RNG hash')
        key = (j['request_id'],j['seed'])
        if key in rng and rng[key]!=state: raise ValueError('Unpaired generation starting RNG')
        rng[key] = state
        matched[(j['request_id'],j['seed'],j['arm'])] = r['em']
    by_arm = collections.defaultdict(list)
    for (rid,seed,arm),em in matched.items(): by_arm[arm].append((rid,seed,em))
    def macro(items):
        groups = collections.defaultdict(list)
        for rid,seed,value in items: groups[plan['families'][rid]].append(value)
        return math.fsum(math.fsum(v)/len(v) for v in groups.values())/len(groups)
    results = {}
    for arm, items in by_arm.items():
        wins = losses = 0; deltas = []
        for rid,seed,em in items:
            base = matched[(rid,seed,'equal')]
            wins += em>base; losses += em<base; deltas.append((rid,seed,em-base))
        results[arm] = dict(macro_em=macro(items), macro_delta_to_equal=macro(deltas),
                           wins=wins, losses=losses, n=len(items))
    contrasts = [(rid,seed,em-matched[(rid,seed,'probe_low')])
                 for (rid,seed,arm),em in matched.items() if arm=='probe_high']
    candidates = ['softmax_t'+str(t) for t in CONFIG['calibration']['temperature_candidates']]
    # Larger T breaks a tie; this is development selection, not confirmation.
    selected = max(candidates,key=lambda a:(results[a]['macro_em'],float(a.split('_t')[1])))
    contrast = macro(contrasts) if contrasts else None
    gain = results[selected]['macro_delta_to_equal']
    if gain <= 0:
        next_action = 'No measured improvement over equal: do not promote dynamic weights.'
    elif contrast is None or contrast <= 0:
        next_action = 'Temperature has a development gain but score-order utility is unvalidated: investigate evidence ranking before promotion.'
    else:
        next_action = 'Freeze this candidate and confirm on new independent requests; do not tune on confirmation outcomes.'
    return dict(status='development_measurements_complete_no_independent_confirmation',
        arms=results, proposed_temperature=float(selected.split('_t')[1]),
        probe_high_minus_low_macro_em=contrast,
        probe_pairs=len(contrasts), probe_families=len({plan['families'][r] for r,_,_ in contrasts}),
        probe_macro_scope='only families with non-tied eligible high/low pairs',
        next_action=next_action, auto_promote_default=False,
        new_heldout_confirmation_required=True,
        limitations=['Repeated seeds are not independent requests.',
                     'Historical development requests have already informed design.',
                     'Two-member perturbations do not identify an expert utility function.',
                     'No confidence or adapter-specific performance table is used online.'])
