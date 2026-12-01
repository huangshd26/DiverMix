"""The frozen rho16/eta1 selection with conditional original Choice weights."""
import math
from choice_dpp_r16_routing import select as select_equal


def select(probabilities, kernel, expert_ids):
    result = select_equal(probabilities, kernel, expert_ids)
    selected = [float(probabilities[e]) for e in result['expert_ids']]
    mass = math.fsum(selected)
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError('Selected Choice mass must be positive and finite')
    result['weights'] = [p / mass for p in selected]
    result['selected_choice_mass'] = mass
    result['weighting'] = 'original Choice probabilities normalized on the frozen DPP subset'
    return result
