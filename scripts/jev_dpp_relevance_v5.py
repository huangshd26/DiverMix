"""Raw request + one public card -> uniform 0-4 relevance -> native softmax.

No request graph, shared requirements, deterministic semantic matcher or caps.
Import/payload preparation is offline; an injected backend supplies real Score.
"""
import copy
import json
import math
from pathlib import Path

from choice_dpp_score_softmax import coefficients
from jev_dpp_score_router import DPPScoreRouter
from jev_semantic_router import COMMON_RULES_EN,digest,finite

CONFIG=json.loads((Path(__file__).resolve().parents[1]/'configs/jev_relevance_score_v5.json').read_text())
VERSION=CONFIG['method_id']
RUBRIC_ID=digest(dict(version=VERSION,common=COMMON_RULES_EN,score=CONFIG['score']))
QUESTION='overall_relevance_v5'


def prepare_score_inputs(request,selected,cards):
    if not isinstance(request,str) or not request.strip():raise ValueError('Expected nonempty original request')
    if not selected or len(set(selected))!=len(selected):raise ValueError('Expected unique nonempty DPP members')
    calls={}
    for eid in selected:
        card=cards.get(eid,{})
        if (card.get('expert_id')!=eid or not isinstance(card.get('description'),str)
                or not card['description'].strip()):raise ValueError('Invalid public card')
        calls[eid]=dict(state=dict(request=request,target_expert=dict(expert_id=eid,description=card['description'])),
            questions={QUESTION:dict(type='score',criteria=list(CONFIG['score']['rubric']),
                instructions=COMMON_RULES_EN+' Protocol '+VERSION+'. '+CONFIG['score']['instructions'])})
    return calls


class RelevanceScorer:
    def __init__(self,backend,cards):self.backend,self.cards=backend,cards

    def evaluate(self,request,selected):
        calls=prepare_score_inputs(request,selected,self.cards)
        for payload in calls.values():
            if not self.backend.fits(**copy.deepcopy(payload)):
                raise ValueError('Full request/card exceed context budget; no truncation or dropped member')
        scores={}
        for eid,payload in calls.items():
            answers=self.backend.ask(**copy.deepcopy(payload),phase='overall_relevance_v5')
            if set(answers)!={QUESTION}:raise ValueError('Missing or foreign v5 Score')
            scores[eid]=finite(answers[QUESTION]['score'],0,4)
        return dict(scores=scores,target_payload_sha256={e:digest(p) for e,p in calls.items()})


class RelevanceRouter(DPPScoreRouter):
    def __init__(self,backend,cards,kernel,expert_ids,temperature=None):
        if temperature is None:temperature=CONFIG['weights']['default_temperature']
        coefficients(['validate'],{'validate':0.},temperature)
        super().__init__(backend,cards,kernel,expert_ids)
        self.temperature=float(temperature);self.scorer=RelevanceScorer(backend,self.cards)

    def route(self,request,probabilities):
        if not isinstance(request,str) or not request.strip():raise ValueError('Empty request')
        selection=self.select(probabilities);ids=selection['expert_ids']
        scored=self.scorer.evaluate(request,ids);weights=coefficients(ids,scored['scores'],self.temperature)
        return dict(algorithm_version=VERSION,rubric_id=RUBRIC_ID,status='ok',request=request,request_sha256=digest(request),
            **scored,selected_expert_ids=ids,k=len(ids),dpp=selection,weights=dict(zip(ids,weights)),
            nonzero_weight_k=sum(w>0 for w in weights),temperature=self.temperature,
            fallback_reason=None,weight_fallback_reason=None,weighting='softmax(raw overall relevance Score/T)')


def decision_weights(decision,metadata,cards):
    if (decision.get('algorithm_version')!=VERSION or decision.get('rubric_id')!=RUBRIC_ID
            or decision.get('status')!='ok'):raise ValueError('Expected successful new v5 decision')
    if any(k in decision for k in ('request_semantics','request_contract','evidence_matches')):
        raise ValueError('Unexpected extracted requirements or evidence caps')
    for key in ('pool_sha256','cards_sha256','kernel_sha256'):
        if not metadata.get(key) or decision.get(key)!=metadata[key]:raise ValueError('Asset snapshot changed')
    ids=decision['selected_expert_ids']
    if (decision['k']!=len(ids) or ids!=decision['dpp']['expert_ids'] or decision['dpp']['k']!=len(ids)):
        raise ValueError('Score changed DPP membership')
    payloads=prepare_score_inputs(decision['request'],ids,cards)
    if (decision.get('request_sha256')!=digest(decision['request'])
            or decision.get('target_payload_sha256')!={e:digest(p) for e,p in payloads.items()}):
        raise ValueError('Request or target payload changed')
    expected=coefficients(ids,decision['scores'],decision['temperature'])
    if (set(decision['weights'])!=set(ids) or decision.get('fallback_reason') is not None
            or decision.get('weight_fallback_reason') is not None
            or decision['nonzero_weight_k']!=sum(w>0 for w in expected)):raise ValueError('Invalid coefficients/fallback')
    for eid,w in zip(ids,expected):
        if not math.isclose(finite(decision['weights'][eid],0,1),w,rel_tol=1e-10,abs_tol=1e-12):
            raise ValueError('Changed raw Score softmax')
    indices=[metadata['local_indices'][e] for e in ids]
    if indices!=decision['dpp']['indices'] or len(set(indices))!=len(ids):raise ValueError('Runtime/DPP alignment changed')
    return indices,expected


def activate_decision(runtime,decision,metadata,cards):
    indices,weights=decision_weights(decision,metadata,cards)
    runtime.activate(indices,weights,fusion=False);runtime.check_activation(indices,weights)
    return indices,weights
