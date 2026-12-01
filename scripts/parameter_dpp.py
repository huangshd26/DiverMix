"""Deterministic variable-size parameter DPP selection; no model or label access."""
import itertools
import math
import numpy as np


def greedy_map(probabilities, kernel, rho=4.0, eta=1.0, tol=1e-10):
    p = np.asarray(probabilities, dtype=np.float64)
    K = np.asarray(kernel, dtype=np.float64)
    n = len(p)
    if K.shape != (n, n) or p.ndim != 1:
        raise ValueError('Kernel/probability shape mismatch')
    if not (math.isfinite(rho) and rho > 0 and math.isfinite(eta) and eta >= 0):
        raise ValueError('Invalid DPP hyperparameters')
    if not np.isfinite(K).all() or not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError('Nonfinite kernel or nonpositive candidate probability')
    if not np.allclose(K, K.T, atol=1e-9, rtol=0):
        raise ValueError('Asymmetric kernel')
    if n == 0:
        return dict(selected=[], k=0, logdet=0.0, trace=[])
    if not np.allclose(np.diag(K), 1, atol=1e-7, rtol=0):
        raise ValueError('Expected unit kernel diagonal')
    if np.linalg.eigvalsh(K)[0] < -1e-7:
        raise ValueError('Indefinite kernel')
    q2 = rho * (p / p.max()) ** eta
    q = np.sqrt(q2)
    L = q[:, None] * K * q[None, :]
    selected, trace = [], []
    while len(selected) < n:
        residual = np.diag(L).copy()
        if selected:
            C = np.linalg.cholesky(L[np.ix_(selected, selected)])
            projections = np.linalg.solve(C, L[selected, :])
            residual -= np.sum(projections ** 2, axis=0)
        residual[selected] = -np.inf
        i = int(np.argmax(residual))  # caller supplies stable ID order
        d = float(residual[i])
        if d <= 1 + tol:
            break
        selected.append(i)
        trace.append(dict(index=i, schur_residual=d, log_gain=math.log(d),
                          quality_squared=float(q2[i]), novelty=d / float(q2[i])))
    return dict(selected=selected, k=len(selected),
                logdet=sum(t['log_gain'] for t in trace), trace=trace)


def exact_map(probabilities, kernel, rho=4.0, eta=1.0):
    """Small-instance objective oracle, not a generation-quality oracle."""
    p = np.asarray(probabilities, dtype=np.float64)
    if len(p) > 16:
        raise ValueError('Exhaustive audit limited to 16 candidates')
    q = np.sqrt(rho * (p / p.max()) ** eta) if len(p) else p
    L = q[:, None] * np.asarray(kernel) * q[None, :]
    best, objective = [], 0.0
    for k in range(1, len(p) + 1):
        for subset in itertools.combinations(range(len(p)), k):
            sign, value = np.linalg.slogdet(L[np.ix_(subset, subset)])
            if sign > 0 and value > objective + 1e-10:
                best, objective = list(subset), float(value)
    return dict(selected=best, k=len(best), logdet=objective)
