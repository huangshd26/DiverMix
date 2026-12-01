"""Opt-in v4: shared operation graph -> enforced bounded Score -> softmax.

No API is called at import/preparation. Old v3 caches are never valid here.
No clipping: an out-of-ceiling backend score is an explicit failure.
"""
import copy
import json
import math
from pathlib import Path

from choice_dpp_score_softmax import coefficients
from jev_dpp_score_router import DPPScoreRouter
from jev_request_semantics_v4 import extract_semantics, match_card
from jev_semantic_router import COMMON_RULES_EN, digest, finite

CONFIG = json.loads((Path(__file__).resolve().parents[1]/'configs/jev_request_fit_score_v4.json').read_text())
VERSION = CONFIG['method_id']
RUBRIC_ID = digest(CONFIG)
QUESTION = 'evidence_bounded_fit_v4'


def prepare_score_inputs(request, selected, cards):
    if not selected or len(set(selected)) != len(selected):
        raise ValueError('Expected unique nonempty DPP members')
    contract = extract_semantics(request)
    calls, matches = {}, {}
    for eid in selected:
        card = cards.get(eid, {})
        if card.get('expert_id') != eid:
            raise ValueError('Missing or invalid target expert card')
        evidence = match_card(contract, card.get('description'))
        cap = evidence['maximum_score']
        matches[eid] = evidence
        calls[eid] = dict(state=dict(request=request, request_semantics=copy.deepcopy(contract),
            target_expert=dict(expert_id=eid, description=card['description']),
            evidence_ceiling=copy.deepcopy(evidence)),
            questions={QUESTION:dict(type='score', criteria=CONFIG['score']['rubric'][:cap+1],
                instructions=COMMON_RULES_EN+' Protocol '+VERSION+'. '+CONFIG['score']['instructions'])})
    return contract, matches, calls


class EvidenceFitScorer:
    def __init__(self, backend, cards): self.backend, self.cards = backend, cards

    def evaluate(self, request, selected):
        contract, matches, calls = prepare_score_inputs(request, selected, self.cards)
        # All target payloads must fit before the first possible paid request.
        for payload in calls.values():
            if not self.backend.fits(**copy.deepcopy(payload)):
                raise ValueError('Payload exceeds context budget; no truncation or dropped member')
        scores = {}
        for eid, payload in calls.items():
            answers = self.backend.ask(**copy.deepcopy(payload), phase='evidence_fit_v4')
            if set(answers) != {QUESTION}: raise ValueError('Foreign or missing v4 Score answer')
            scores[eid] = finite(answers[QUESTION]['score'], 0, matches[eid]['maximum_score'])
        return dict(scores=scores, request_semantics=contract, evidence_matches=matches,
                    target_payload_sha256={eid:digest(p) for eid,p in calls.items()})


class EvidenceFitRouter(DPPScoreRouter):
    def __init__(self, backend, cards, kernel, expert_ids, temperature=None):
        if temperature is None: temperature = CONFIG['weights']['default_temperature']
        coefficients(['validation'], {'validation':0.}, temperature)
        super().__init__(backend, cards, kernel, expert_ids)
        self.temperature = float(temperature)
        self.scorer = EvidenceFitScorer(backend, self.cards)

    def route(self, request, probabilities):
        if not isinstance(request, str) or not request.strip(): raise ValueError('Empty request')
        selection = self.select(probabilities)
        ids = selection['expert_ids']
        scored = self.scorer.evaluate(request, ids)
        weights = coefficients(ids, scored['scores'], self.temperature)
        return dict(algorithm_version=VERSION, rubric_id=RUBRIC_ID, status='ok',
            request=request, request_sha256=digest(request), **scored,
            selected_expert_ids=ids, k=len(ids), dpp=selection,
            weights=dict(zip(ids, weights)), nonzero_weight_k=sum(w>0 for w in weights),
            temperature=self.temperature, fallback_reason=None, weight_fallback_reason=None,
            weighting='softmax(raw evidence-bounded Score / T)')


def decision_weights(decision, metadata, cards):
    if (decision.get('algorithm_version') != VERSION or decision.get('rubric_id') != RUBRIC_ID
            or decision.get('status') != 'ok'):
        raise ValueError('Expected successful v4 decision, never a v3 score cache')
    for key in ('pool_sha256','cards_sha256','kernel_sha256'):
        if not metadata.get(key) or decision.get(key) != metadata[key]: raise ValueError('Asset snapshot changed')
    ids = decision['selected_expert_ids']
    if (decision['k'] != len(ids) or ids != decision['dpp']['expert_ids']
            or decision['dpp']['k'] != len(ids)):
        raise ValueError('Score changed DPP membership')
    contract, matches, payloads = prepare_score_inputs(decision['request'], ids, cards)
    if (decision.get('request_sha256') != digest(decision['request'])
            or contract != decision['request_semantics'] or matches != decision['evidence_matches']
            or decision.get('target_payload_sha256') != {e:digest(p) for e,p in payloads.items()}):
        raise ValueError('Changed request, evidence ceiling or scoring payload')
    for eid in ids: finite(decision['scores'][eid],0,matches[eid]['maximum_score'])
    expected = coefficients(ids, decision['scores'], decision['temperature'])
    if (set(decision['weights']) != set(ids) or decision.get('fallback_reason') is not None
            or decision.get('weight_fallback_reason') is not None
            or decision['nonzero_weight_k'] != sum(w>0 for w in expected)):
        raise ValueError('Invalid coefficients or fallback')
    for e,w in zip(ids,expected):
        if not math.isclose(finite(decision['weights'][e],0,1),w,abs_tol=1e-12,rel_tol=1e-10):
            raise ValueError('Changed softmax weights')
    indices = [metadata['local_indices'][e] for e in ids]
    if indices != decision['dpp']['indices'] or len(set(indices)) != len(ids):
        raise ValueError('DPP/runtime alignment changed')
    return indices, expected


def activate_decision(runtime, decision, metadata, cards):
    indices, weights = decision_weights(decision, metadata, cards)
    runtime.activate(indices, weights, fusion=False)
    runtime.check_activation(indices, weights)
    return indices, weights
