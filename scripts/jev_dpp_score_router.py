"""Cached Choice -> quality-floor Parameter DPP -> conditional Score Mixture.

DPP alone controls membership. Score changes coefficients, never the selected
set. This module makes no API calls at import time and never calls Noul.
"""
import math

import numpy as np

from parameter_dpp_quality_floor import select as select_floor
from jev_semantic_router import Router, finite

VERSION = 'jev-choice-parameter-dpp-b095-score-v1'
BETA = .95


def score_weights(selected, scores):
    """Keep zero-score members; use same-set equal weights only if all are zero."""
    if not selected or len(set(selected)) != len(selected) or set(scores) != set(selected):
        raise ValueError('Expected one Score for every DPP member')
    values = {eid: finite(scores[eid], 0, 4) for eid in selected}
    total = math.fsum(values.values())
    if total == 0:
        return {eid: 1/len(selected) for eid in selected}, 'all_scores_zero_equal'
    return {eid: values[eid]/total for eid in selected}, None


class DPPScoreRouter:
    def __init__(self, backend, cards, kernel, expert_ids):
        self.expert_ids = list(expert_ids)
        if (not self.expert_ids or len(set(self.expert_ids)) != len(self.expert_ids)
                or set(cards) != set(self.expert_ids)):
            raise ValueError('Card/Kernel registry identity mismatch')
        self.cards = {}
        for eid in self.expert_ids:
            card = cards[eid]
            if card.get('expert_id') != eid or not isinstance(card.get('description'), str) or not card['description'].strip():
                raise ValueError('Invalid expert card')
            # Only the frozen public description is passed to Score.
            self.cards[eid] = dict(expert_id=eid, description=card['description'])
        self.kernel = np.array(kernel, dtype=np.float64, copy=True)
        if (self.kernel.shape != (len(self.expert_ids),)*2
                or not np.isfinite(self.kernel).all()
                or not np.allclose(self.kernel, self.kernel.T, atol=1e-10, rtol=0)
                or not np.allclose(np.diag(self.kernel), 1., atol=1e-8, rtol=0)):
            raise ValueError('Expected finite symmetric unit-diagonal Parameter Kernel')
        if np.linalg.eigvalsh(self.kernel).min() < -1e-8:
            raise ValueError('Parameter Kernel is not PSD')
        self.kernel.setflags(write=False)
        self.scorer = Router(backend, self.cards)

    def select(self, probabilities):
        """Reuse the frozen beta=.95 selector without doing any Score calls."""
        for value in probabilities.values():
            finite(value, 0, 1)
        result = select_floor(probabilities, self.kernel, self.expert_ids, beta=BETA)
        result['conditional_choice_weights'] = result.pop('weights')
        result.pop('weighting')
        return result

    def route(self, request, probabilities):
        if not isinstance(request, str) or not request.strip():
            raise ValueError('Expected a nonempty original request')
        selection = self.select(probabilities)
        selected = selection['expert_ids']
        # Reuse the original English rubric, conditional on the FULL DPP set.
        scores = self.scorer.scores(request, selected)
        weights, fallback = score_weights(selected, scores)
        return dict(
            algorithm_version=VERSION, status='ok', request=request,
            selected_expert_ids=selected, k=len(selected), scores=scores,
            weights=weights, nonzero_weight_k=sum(w > 0 for w in weights.values()),
            fallback_reason=None, weight_fallback_reason=fallback,
            dpp=selection, selection_policy='DPP only; no Score deletion or Noul',
            weighting='Score/sum(Score); all-zero -> same-set equal',
            score_scope='request and complete selected public expert descriptions',
        )
