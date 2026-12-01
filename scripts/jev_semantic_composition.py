"""Composition boundary: validated semantic decisions -> native sum-of-BA.

No LoGo activation scores are called or used. Current frozen193 native scaling
is alpha/r=1; the runtime preserves it. IDs map through the frozen local index.
"""
import math
from jev_semantic_router import finite


def decision_weights(decision, pool_metadata):
    if decision.get('status') not in {'ok','base_fallback'}: raise ValueError('Cannot execute a routing error')
    ids=decision['selected_expert_ids']; weights=decision['weights']; scores=decision['scores']
    if len(set(ids))!=len(ids) or decision['k']!=len(ids) or set(weights)!=set(ids) or set(scores)!=set(ids):
        raise ValueError('Inconsistent membership/weights/scores')
    if decision['pool_sha256']!=pool_metadata['pool_sha256'] or decision['cards_sha256']!=pool_metadata['cards_sha256']:
        raise ValueError('Decision belongs to another pool/card snapshot')
    if not ids:
        if decision['status']!='base_fallback':raise ValueError('Empty successful decision')
        return [],[]
    if decision['status']!='ok' or decision.get('fallback_reason') is not None:raise ValueError('Nonempty fallback')
    for i in ids:
        if i not in pool_metadata['local_indices']:raise ValueError('Unknown expert ID')
        finite(scores[i],0,4);finite(weights[i],0,1)
        if scores[i]<=0:raise ValueError('Zero-score member survived audit')
    z=sum(scores.values())
    if not math.isclose(sum(weights.values()),1,abs_tol=1e-10):raise ValueError('Invalid weight sum')
    if any(not math.isclose(weights[i],scores[i]/z,rel_tol=1e-10,abs_tol=1e-12) for i in ids):
        raise ValueError('Weights do not follow final Score normalization')
    return [pool_metadata['local_indices'][i] for i in ids],[weights[i] for i in ids]


def pack_updates(factors, coefficients, native_scalings):
    """Generic independent-rank mathematical reference; folds scale into B once."""
    import torch
    if not factors or len(factors)!=len(coefficients) or len(factors)!=len(native_scalings):raise ValueError('Bad factors')
    for (a,b),w,g in zip(factors,coefficients,native_scalings):
        if a.ndim!=2 or b.ndim!=2 or b.shape[1]!=a.shape[0]:raise ValueError('Bad factor shape')
        finite(w,0,1)
        if not math.isfinite(g):raise ValueError('Invalid native scaling')
    return torch.cat([a for a,b in factors],dim=0),torch.cat([b*(w*g) for (a,b),w,g in zip(factors,coefficients,native_scalings)],dim=1)


def activate_decision(runtime, decision, pool_metadata):
    indices,weights=decision_weights(decision,pool_metadata)
    runtime.activate(indices,weights,fusion=False)
    runtime.check_activation(indices,weights)
    return indices,weights
