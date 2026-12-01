"""Frozen selected set: Choice quality and/or Parameter Kernel -> native weights.

Only existing probabilities and parameter geometry enter this module. No Score,
request text, expert descriptions, labels, norms, learned parameters or APIs.
"""
import math
import numpy as np

from parameter_dpp_quality_floor import quality_squared

VERSION='choice-parameter-kernel-conditional-probability-v1'
VARIANTS=('quality','kernel','joint')

def compute(probabilities,kernel,expert_ids,selected_indices,variant):
    if variant not in VARIANTS:raise ValueError('Unknown authorized weight variant')
    if len(set(expert_ids))!=len(expert_ids) or set(probabilities)!=set(expert_ids):
        raise ValueError('Choice/registry identity mismatch')
    p=np.asarray([probabilities[e] for e in expert_ids],dtype=np.float64)
    K=np.asarray(kernel,dtype=np.float64);ix=list(selected_indices)
    if (not np.isfinite(p).all() or min(p)<0 or not math.isclose(float(p.sum()),1.,abs_tol=1e-10)
            or K.shape!=(len(p),len(p))):raise ValueError('Invalid Choice or Kernel')
    if (not ix or len(set(ix))!=len(ix) or any(type(i) is not int or i<0 or i>=len(p) for i in ix)
            or min(p[ix])<=0):raise ValueError('Invalid frozen positive-Choice selected set')
    # Reuse global positive Choice pmax, never normalize quality on the subset.
    positive=np.flatnonzero(p>0);q2_all=quality_squared(p[positive],.95)
    lookup=dict(zip(positive,q2_all));q2=np.asarray([lookup[i] for i in ix])
    sub=K[np.ix_(ix,ix)]
    if (not np.isfinite(sub).all() or not np.allclose(sub,sub.T,atol=1e-12,rtol=0)
            or not np.allclose(np.diag(sub),1.,atol=1e-10,rtol=0)):
        raise ValueError('Expected finite symmetric unit-diagonal selected Kernel')
    C=np.linalg.cholesky(sub);invC=np.linalg.solve(C,np.eye(len(ix)))
    novelty=1/np.square(invC).sum(axis=0)
    if min(novelty)<=0 or max(novelty)>1+1e-10:raise ValueError('Invalid conditional novelty')
    full_odds=q2*novelty
    if min(full_odds)<math.exp(-1e-10)-1e-9 or max(full_odds)>16+1e-9:
        raise ValueError('Expected frozen rho16 delete-refined DPP selection')
    used_odds={'quality':q2,'kernel':novelty,'joint':full_odds}[variant]
    inclusion=used_odds/(1+used_odds);weights=inclusion/inclusion.sum()
    if min(weights)<=0 or not math.isclose(float(weights.sum()),1.,abs_tol=1e-12):
        raise ValueError('Invalid positive normalized coefficients')
    return dict(algorithm_version=VERSION,variant=variant,indices=ix,expert_ids=[expert_ids[i] for i in ix],
        k=len(ix),weights=weights.tolist(),choice_probabilities=p[ix].tolist(),global_choice_pmax=float(p.max()),
        quality_squared=q2.tolist(),conditional_novelty=novelty.tolist(),
        joint_conditional_odds=full_odds.tolist(),used_conditional_odds=used_odds.tolist(),
        conditional_inclusion=inclusion.tolist(),nonzero_weight_k=len(ix),weight_fallback_reason=None,
        weighting='normalize(d/(1+d)); d='+{'quality':'q2','kernel':'nu','joint':'q2*nu'}[variant],
        rho=16.,eta=1.,beta=.95)
