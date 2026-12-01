"""Equal direction coefficients: native BA coefficients are 1/(k * norm_i).

Norms are the frozen full-adapter FP32 effective-update norms (all 64 target
modules). Do not renormalize these coefficients or compensate total strength.
"""
import math


def coefficients(expert_ids, norms_by_id):
    if not expert_ids or len(set(expert_ids)) != len(expert_ids):
        raise ValueError('Expected a nonempty unique selected expert list')
    values = []
    for eid in expert_ids:
        norm = norms_by_id[eid]
        if isinstance(norm, bool) or not math.isfinite(norm) or norm <= 0:
            raise ValueError('Expected finite positive effective-update norms')
        values.append((1. / len(expert_ids)) / float(norm))
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError('Invalid normalized-update coefficient')
    return values
