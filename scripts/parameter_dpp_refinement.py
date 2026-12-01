"""Add/delete/1-swap MAP refinement, independent of generation and task labels."""
import itertools
import math
import numpy as np


def _validated_matrix(likelihood_kernel):
    L = np.asarray(likelihood_kernel, dtype=np.float64)
    if L.ndim != 2 or L.shape[0] != L.shape[1]:
        raise ValueError('Expected a square likelihood kernel')
    if not np.isfinite(L).all() or not np.allclose(L, L.T, atol=1e-9, rtol=0):
        raise ValueError('Nonfinite or asymmetric likelihood kernel')
    if len(L) and np.linalg.eigvalsh(L)[0] < -1e-7:
        raise ValueError('Likelihood kernel is not PSD')
    return L


def _logdet_cholesky(L, subset):
    if not subset:
        return 0.0
    try:
        C = np.linalg.cholesky(L[np.ix_(subset, subset)])
    except np.linalg.LinAlgError:
        return -math.inf
    return float(2 * np.log(np.diag(C)).sum())


def neighbors(selected, size):
    """Canonical exhaustive neighborhood; deterministic tie order add/delete/swap."""
    selected = tuple(sorted(selected))
    outside = [i for i in range(size) if i not in selected]
    for added in outside:
        yield tuple(sorted((*selected, added))), 'add', None, added
    for removed in selected:
        retained = tuple(i for i in selected if i != removed)
        yield retained, 'delete', removed, None
    for removed in selected:
        retained = tuple(i for i in selected if i != removed)
        for added in outside:
            yield tuple(sorted((*retained, added))), 'swap', removed, added


def local_refine_map(likelihood_kernel, initial_selected, tol=1e-10):
    """Best improving move until add/delete/1-swap local optimality.

    tol is an absolute LOG-objective gain threshold. Recompute small Cholesky
    factors; do not add diagonal jitter or impose a cardinality cap.
    """
    L = _validated_matrix(likelihood_kernel)
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError('Expected a finite positive log-gain tolerance')
    raw = list(initial_selected)
    if any(not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_)) for i in raw):
        raise ValueError('Expected integer indices')
    if len(set(raw)) != len(raw) or any(i < 0 or i >= len(L) for i in raw):
        raise ValueError('Duplicate or out-of-range selected indices')
    selected = tuple(sorted(int(i) for i in raw))
    current = _logdet_cholesky(L, selected)
    if not math.isfinite(current):
        raise ValueError('Initial selected submatrix is singular or non-positive definite')
    cache = {selected: current}
    trace = []
    evaluations = 0
    while True:
        best_subset, best_value, best_move = selected, current, None
        largest_gain = -math.inf
        for candidate, operation, removed, added in neighbors(selected, len(L)):
            if candidate not in cache:
                cache[candidate] = _logdet_cholesky(L, candidate)
            value = cache[candidate]
            evaluations += 1
            largest_gain = max(largest_gain, value-current)
            if value > best_value + tol:
                best_subset, best_value = candidate, value
                best_move = (operation, removed, added)
        if best_move is None:
            break
        operation, removed, added = best_move
        trace.append(dict(operation=operation, removed=removed, added=added,
                          before=list(selected), after=list(best_subset),
                          logdet_before=current, logdet_after=best_value,
                          log_gain=best_value-current))
        selected, current = best_subset, best_value
    return dict(selected=list(selected), k=len(selected), logdet=current,
                trace=trace, iterations=len(trace), converged=True,
                termination='no_add_delete_swap_gain_above_tol',
                maximum_remaining_gain=largest_gain if math.isfinite(largest_gain) else None,
                neighborhood_evaluations=evaluations, unique_subsets_evaluated=len(cache),
                log_gain_tolerance=tol)


def exact_map_pruned(likelihood_kernel, max_eligible=18):
    """Exact small search after a valid PSD-DPP diagonal bound.

    If L_ii <= 1, its Schur residual in any nonsingular conditioning set is
    <= L_ii <= 1. Removing such an item never decreases det(L_S). Thus at
    least one global MAP solution lies wholly among L_ii > 1. This pruning
    concerns the DPP objective only; it is not a task-quality cutoff.
    """
    L = _validated_matrix(likelihood_kernel)
    eligible = np.flatnonzero(np.diag(L) > 1).tolist()
    if len(eligible) > max_eligible:
        raise ValueError('Exact-search eligible set exceeds frozen budget')
    best_subset, best_value = [], 0.0
    evaluations = 1
    for k in range(1, len(eligible)+1):
        for subset in itertools.combinations(eligible, k):
            sign, value = np.linalg.slogdet(L[np.ix_(subset, subset)])
            evaluations += 1
            if sign > 0 and value > best_value:
                best_subset, best_value = list(subset), float(value)
    return dict(selected=best_subset, k=len(best_subset), logdet=best_value,
                eligible=eligible, excluded=[i for i in range(len(L)) if i not in eligible],
                subsets_evaluated=evaluations,
                certificate='PSD Schur residual <= L_ii; an optimum excludes all L_ii <= 1')
