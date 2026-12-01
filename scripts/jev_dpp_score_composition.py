"""Validate DPP membership and Score coefficients, then activate native sum(w BA)."""
import math

from jev_dpp_score_router import VERSION, score_weights
from jev_semantic_router import finite


def decision_weights(decision, pool_metadata):
    if decision.get('algorithm_version') != VERSION or decision.get('status') != 'ok':
        raise ValueError('Expected a successful DPP Score decision')
    for key in ['pool_sha256', 'cards_sha256', 'kernel_sha256']:
        if not pool_metadata.get(key) or decision.get(key) != pool_metadata[key]:
            raise ValueError('Decision belongs to another pool/card/Kernel snapshot')
    selected = decision['selected_expert_ids']
    if decision['k'] != len(selected) or selected != decision['dpp']['expert_ids']:
        raise ValueError('Score changed the DPP set')
    expected, fallback = score_weights(selected, decision['scores'])
    actual = decision['weights']
    if set(actual) != set(selected) or decision.get('weight_fallback_reason') != fallback:
        raise ValueError('Score normalization or fallback mismatch')
    if decision.get('fallback_reason') is not None:
        raise ValueError('Unexpected Base fallback')
    for eid in selected:
        if eid not in pool_metadata['local_indices']:
            raise ValueError('Unknown selected adapter')
        value = finite(actual[eid], 0, 1)
        if not math.isclose(value, expected[eid], rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError('Actual coefficient differs from Score normalization')
    if not math.isclose(math.fsum(actual.values()), 1., abs_tol=1e-10):
        raise ValueError('Invalid weight sum')
    if decision['nonzero_weight_k'] != sum(actual[eid] > 0 for eid in selected):
        raise ValueError('Invalid nonzero coefficient count')
    indices = [pool_metadata['local_indices'][eid] for eid in selected]
    if len(set(indices)) != len(indices) or indices != decision['dpp']['indices']:
        raise ValueError('DPP and runtime indices do not align')
    return indices, [actual[eid] for eid in selected]


def activate_decision(runtime, decision, pool_metadata):
    indices, weights = decision_weights(decision, pool_metadata)
    runtime.activate(indices, weights, fusion=False)
    runtime.check_activation(indices, weights)
    return indices, weights
