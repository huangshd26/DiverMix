"""Explicit beta=.95, rho16/eta1 quality-floor DPP, equal 1/k Mixture."""
from parameter_dpp_quality_floor import select as select_floor

BETA = .95


def select(probabilities, kernel, expert_ids):
    result = select_floor(probabilities, kernel, expert_ids, beta=BETA)
    result['conditional_choice_weights'] = result['weights']
    result['weights'] = [1/result['k']]*result['k']
    result['weighting'] = 'equal 1/k; quality floor only affects DPP selection'
    return result
