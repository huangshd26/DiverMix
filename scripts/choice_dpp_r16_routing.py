"""Frozen rho16/eta1 routing from cached Choice and the exact parameter kernel."""
import math
import numpy as np
from parameter_dpp import greedy_map
from parameter_dpp_refinement import local_refine_map

RHO=16.0
ETA=1.0
RESIDUAL_TOL=1e-10


def select(probabilities,kernel,expert_ids):
    K=np.asarray(kernel,dtype=np.float64)
    if len(set(expert_ids))!=len(expert_ids) or set(probabilities)!=set(expert_ids):
        raise ValueError('Choice/registry identity mismatch')
    values=np.array([probabilities[e] for e in expert_ids],dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values<0) or not math.isclose(float(values.sum()),1,abs_tol=1e-10):
        raise ValueError('Invalid frozen Choice distribution')
    if K.shape!=(len(values),len(values)):
        raise ValueError('Kernel/registry shape mismatch')
    candidates=sorted(np.flatnonzero(values>0).tolist(),key=lambda i:expert_ids[i])
    p=values[candidates];subK=K[np.ix_(candidates,candidates)]
    greedy=greedy_map(p,subK,RHO,ETA,RESIDUAL_TOL)
    q=np.sqrt(RHO*(p/p.max())**ETA);L=q[:,None]*subK*q[None,:]
    refined=local_refine_map(L,greedy['selected'],math.log1p(RESIDUAL_TOL))
    indices=sorted(candidates[i] for i in refined['selected'])
    if not indices:raise ValueError('rho16 with nonempty valid candidates must select at least one')
    return dict(indices=indices,weights=[1/len(indices)]*len(indices),
                expert_ids=[expert_ids[i] for i in indices],k=len(indices),
                candidates=candidates,greedy=greedy,refined=refined,
                rho=RHO,eta=ETA,logdet=refined['logdet'])
