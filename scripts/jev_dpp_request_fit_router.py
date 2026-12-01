"""Shared request contract -> isolated target Score -> unchanged softmax Mixture.

New opt-in version. Importing or preparing payloads never invokes an API.
Choice, floor-DPP, historical scoring modules and runtime arithmetic are reused
without modifying their source. Real scores require a new backend cache.
"""
import copy
import json
import math
from pathlib import Path

from choice_dpp_score_softmax import coefficients
from jev_dpp_score_router import DPPScoreRouter
from jev_request_contract import extract_request_contract
from jev_semantic_router import COMMON_RULES_EN, digest, finite

CONFIG = json.loads((Path(__file__).resolve().parents[1]/'configs/jev_request_fit_score_v3.json').read_text())
VERSION = CONFIG['method_id']
SCORE_EN = CONFIG['score']['instructions']
RUBRIC_EN = CONFIG['score']['rubric']
RUBRIC_ID = digest(dict(common=COMMON_RULES_EN, instructions=SCORE_EN, criteria=RUBRIC_EN))
SCHEMA_VERSION = CONFIG['request_contract']['schema_version']
QUESTION_KEY = 'request_fit'
DEFAULT_TEMPERATURE = CONFIG['weights']['default_temperature']


def prepare_score_inputs(request, selected, cards):
    """One extraction, identical contract, exactly one target in each payload."""
    if not selected or len(set(selected)) != len(selected):
        raise ValueError('Expected unique nonempty DPP members')
    contract = extract_request_contract(request)
    calls = {}
    for eid in selected:
        card = cards.get(eid, {})
        if (card.get('expert_id') != eid or not isinstance(card.get('description'), str)
                or not card['description'].strip()):
            raise ValueError('Missing or invalid frozen target expert card')
        state = dict(request=request, request_contract=copy.deepcopy(contract),
                     target_expert=dict(expert_id=eid, description=card['description']))
        questions = {QUESTION_KEY: dict(type='score', criteria=list(RUBRIC_EN),
            instructions=COMMON_RULES_EN + f' Protocol: {VERSION}. '
                         'The only target is target_expert in state. ' + SCORE_EN)}
        calls[eid] = dict(state=state, questions=questions)
    return contract, calls


class RequestFitScorer:
    def __init__(self, backend, cards):
        self.backend, self.cards = backend, cards

    def evaluate(self, request, selected):
        contract, calls = prepare_score_inputs(request, selected, self.cards)
        # Check every payload before the first paid call; never truncate a
        # request/card or silently drop an expert to fit a context budget.
        for payload in calls.values():
            if not self.backend.fits(**copy.deepcopy(payload)):
                raise ValueError('Original request, contract and target exceed context budget')
        scores = {}
        for eid, payload in calls.items():
            answers = self.backend.ask(**copy.deepcopy(payload), phase='score_request_fit_v3')
            if set(answers) != {QUESTION_KEY}:
                raise ValueError('Missing or foreign target Score answer')
            scores[eid] = finite(answers[QUESTION_KEY]['score'], 0, 4)
        return dict(scores=scores, request_contract=contract,
                    request_contract_sha256=digest(contract),
                    target_payload_sha256={eid: digest(p) for eid, p in calls.items()})


class RequestFitScoreRouter(DPPScoreRouter):
    def __init__(self, backend, cards, kernel, expert_ids, temperature=DEFAULT_TEMPERATURE):
        # Validate T before a route can make a paid call, using the frozen mapper.
        coefficients(['validate'], {'validate': 0.}, temperature)
        super().__init__(backend, cards, kernel, expert_ids)
        self.temperature = float(temperature)
        self.scorer = RequestFitScorer(backend, self.cards)

    def route(self, request, probabilities):
        if not isinstance(request, str) or not request.strip():
            raise ValueError('Expected a nonempty original request')
        selection = self.select(probabilities)
        selected = selection['expert_ids']
        scored = self.scorer.evaluate(request, selected)
        values = coefficients(selected, scored['scores'], self.temperature)
        return dict(algorithm_version=VERSION, rubric_id=RUBRIC_ID, status='ok',
                    request=request, request_sha256=digest(request), **scored,
                    selected_expert_ids=selected, k=len(selected), dpp=selection,
                    weights=dict(zip(selected, values)), nonzero_weight_k=sum(w > 0 for w in values),
                    temperature=self.temperature, fallback_reason=None,
                    weight_fallback_reason=None, weighting='softmax(raw Score / T)',
                    selection_policy='DPP only; Score never deletes members',
                    score_scope='original request + shared contract + target public card only')


def decision_weights(decision, pool_metadata):
    """Reject stale schemas, altered contracts, membership and invalid weights."""
    if (decision.get('algorithm_version') != VERSION or decision.get('status') != 'ok'
            or decision.get('rubric_id') != RUBRIC_ID):
        raise ValueError('Expected current successful target-only request-fit decision')
    for key in ('pool_sha256', 'cards_sha256', 'kernel_sha256'):
        if not pool_metadata.get(key) or decision.get(key) != pool_metadata[key]:
            raise ValueError('Decision belongs to another pool/card/Kernel snapshot')
    contract = extract_request_contract(decision['request'])
    if (decision.get('request_sha256') != digest(decision['request'])
            or decision.get('request_contract') != contract
            or decision.get('request_contract_sha256') != digest(contract)):
        raise ValueError('Request contract changed or is not derived from the original request')
    selected = decision['selected_expert_ids']
    if (decision['k'] != len(selected) or selected != decision['dpp']['expert_ids']
            or decision['dpp'].get('k') != len(selected)):
        raise ValueError('Score changed DPP membership')
    expected = coefficients(selected, decision['scores'], decision['temperature'])
    weights = decision['weights']
    if (set(weights) != set(selected) or decision.get('fallback_reason') is not None
            or decision.get('weight_fallback_reason') is not None
            or decision.get('nonzero_weight_k') != sum(w > 0 for w in expected)):
        raise ValueError('Invalid membership, fallback or nonzero coefficient count')
    for eid, value in zip(selected, expected):
        if not math.isclose(finite(weights[eid], 0, 1), value, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError('Coefficient differs from raw Score softmax')
    if not math.isclose(math.fsum(weights.values()), 1., abs_tol=1e-10):
        raise ValueError('Invalid coefficient sum')
    indices = [pool_metadata['local_indices'][eid] for eid in selected]
    if len(set(indices)) != len(indices) or indices != decision['dpp']['indices']:
        raise ValueError('DPP and runtime indices do not align')
    return indices, [weights[eid] for eid in selected]


def activate_decision(runtime, decision, pool_metadata):
    indices, weights = decision_weights(decision, pool_metadata)
    runtime.activate(indices, weights, fusion=False)
    runtime.check_activation(indices, weights)
    return indices, weights
