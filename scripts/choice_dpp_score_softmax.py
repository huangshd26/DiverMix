"""Temperature softmax on unchanged raw legacy responsibility scores."""
import math


def coefficients(expert_ids, scores, temperature):
    if not expert_ids or len(set(expert_ids)) != len(expert_ids) or set(scores) != set(expert_ids):
        raise ValueError('Expected one raw Score for each unique selected expert')
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Expected a finite positive weight-mapping temperature')
    values = []
    for eid in expert_ids:
        value = scores[eid]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 4:
            raise ValueError('Expected finite original raw Score in [0,4]')
        values.append(float(value))
    # Subtracting the maximum only prevents overflow; it does not change the
    # softmax. Do not divide scores by their sum/max or add uniform blending.
    largest = max(values)
    exps = [math.exp((value-largest)/temperature) for value in values]
    total = math.fsum(exps)
    return [value/total for value in exps]
