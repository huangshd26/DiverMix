"""Validate selected top-k scores without imposing a CPU-only tie order."""
import math


def validate_topk_with_ties(scores, indices, weights, cpu_indices):
    k=len(cpu_indices)
    if len(indices)!=k or len(set(indices))!=k or len(weights)!=k:
        raise AssertionError('Wrong or duplicate selected experts')
    if not all(isinstance(i,int) and 0<=i<len(scores) for i in indices):
        raise AssertionError('Invalid selected expert index')
    if not all(math.isfinite(s) for s in scores):
        raise AssertionError('Nonfinite routing score')
    selected=[scores[i] for i in indices]
    expected=sorted(scores,reverse=True)[:k]
    if selected!=expected:
        raise AssertionError('Selected experts are not a descending top-k, including ties')
    denominator=sum(selected)
    if denominator<=0:
        raise AssertionError('Nonpositive routing normalization')
    for value,weight in zip(selected,weights):
        # Match the original audit's np.allclose(atol=1e-7, rtol=1e-5).
        if not math.isfinite(weight) or weight<0 or not math.isclose(weight,value/denominator,rel_tol=1e-5,abs_tol=1e-7):
            raise AssertionError('Weight does not match the selected score normalization')
    return dict(cpu_index_order_differs=indices!=cpu_indices,
        cpu_selected_members_differ=set(indices)!=set(cpu_indices),
        cutoff_tie_count=sum(s==expected[-1] for s in scores))
