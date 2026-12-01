"""Independent quality-floor DPP variant; original Choice support and fusion p stay intact."""
import math
import numpy as np
from parameter_dpp import greedy_map
from parameter_dpp_refinement import local_refine_map

RHO = 16.0
ETA = 1.0
RESIDUAL_TOL = 1e-10


def quality_squared(probabilities, beta, rho=RHO, eta=ETA):
    """Positive-candidate-only q_i^2 = rho [(1-beta)+beta (p_i/p_max)^eta]."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError('Expected nonempty finite positive candidate probabilities')
    if isinstance(beta, (bool, np.bool_)) or not math.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError('beta must be finite in [0, 1]')
    if not math.isfinite(rho) or rho <= 0 or not math.isfinite(eta) or eta < 0:
        raise ValueError('Invalid rho or eta')
    return rho*((1-beta)+beta*(p/p.max())**eta)


def select(probabilities, kernel, expert_ids, *, beta):
    """Frozen rho16/eta1; beta is explicit, never an implicit production default.

    Zero Choice probabilities remain excluded BEFORE applying the quality floor.
    The floor affects the selection objective, not the final Mixture weights.
    """
    K = np.asarray(kernel, dtype=np.float64)
    if len(set(expert_ids)) != len(expert_ids) or set(probabilities) != set(expert_ids):
        raise ValueError('Choice/registry identity mismatch')
    values = np.array([probabilities[e] for e in expert_ids], dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0) or not math.isclose(float(values.sum()), 1., abs_tol=1e-10):
        raise ValueError('Invalid frozen Choice distribution')
    if K.shape != (len(values), len(values)):
        raise ValueError('Kernel/registry shape mismatch')
    candidates = sorted(np.flatnonzero(values > 0).tolist(), key=lambda i: expert_ids[i])
    p = values[candidates]
    q2 = quality_squared(p, beta)
    relative_quality = q2/RHO
    subK = K[np.ix_(candidates, candidates)]
    # Reparameterize the unchanged, validated forward-Cholesky implementation.
    # max(relative_quality)=1, so its q2 is exactly the intended floor formula.
    greedy = greedy_map(relative_quality, subK, RHO, 1., RESIDUAL_TOL)
    q = np.sqrt(q2)
    L = q[:, None]*subK*q[None, :]
    refined = local_refine_map(L, greedy['selected'], math.log1p(RESIDUAL_TOL))
    indices = sorted(candidates[i] for i in refined['selected'])
    if not indices:
        raise ValueError('rho16 has a strictly positive singleton gain')
    selected_p = [float(values[i]) for i in indices]
    mass = math.fsum(selected_p)
    return dict(indices=indices, expert_ids=[expert_ids[i] for i in indices],
                weights=[p_i/mass for p_i in selected_p], selected_choice_mass=mass,
                k=len(indices), candidates=candidates, quality_squared=q2.tolist(),
                beta=float(beta), rho=RHO, eta=ETA, quality_floor=RHO*(1-beta),
                greedy=greedy, refined=refined, logdet=refined['logdet'],
                weighting='original Choice p normalized only within the selected subset')
