"""Task/output-contract suitability Score; unchanged DPP and linear coefficients."""
from jev_dpp_score_router import DPPScoreRouter, VERSION as OLD_VERSION, score_weights
from jev_dpp_score_composition import decision_weights as original_decision_weights
from jev_semantic_router import Router, COMMON_RULES_EN, digest

VERSION = 'jev-choice-parameter-dpp-b095-task-format-score-v1'
SCORE_EN = (
    "How well does the target expert's declared capability fit the current request's task "
    'and required output contract? Assess task/operation, scope, language and domain when relevant, '
    'and the requested output representation, label vocabulary, granularity, and verbosity constraints. '
    'Give one overall suitability rating using the fixed rubric. '
    'Evaluate the target independently: do not reward uniqueness, penalize overlap, divide a fixed '
    'responsibility budget, or lower a rating because another selected expert can do the same thing. '
    'Do not use Choice rank, Choice probabilities, selected-set position, or benchmark identity. '
    'Use only capabilities and output conventions explicitly supported by the target description. '
    'A missing output convention is unknown, not an explicit conflict; it cannot establish exact '
    'output-contract alignment for level 4. A stated incompatible output representation limits '
    'the rating to level 2 even when the task matches strongly. Do not assume an expert trained '
    'to output answer text instead outputs an option label, or that label strings are freely '
    'interchangeable. Where the request leaves the output contract unconstrained, absence of '
    'a restriction is not a mismatch and level 4 can be supported by an explicit specific task fit. '
    'A fundamental declared task, scope, or language conflict warrants level 0. '
    'Do not solve the request or infer actual accuracy, model behavior, or parameter interference. '
)
RUBRIC_EN = [
    'No identifiable match to the required task, or an explicit fundamental task/scope/language conflict',
    'Only a weak or broad indirect capability match; little support for the required operation',
    'Partial task fit, or strong task fit with an explicitly incompatible output representation or label contract',
    'Strong fit to the core task; the required output contract is compatible or unspecified, without fully explicit exact alignment',
    'Strong specific task fit and explicitly compatible required output representation and label contract, with no stated scope conflict',
]
RUBRIC_ID = digest(dict(common=COMMON_RULES_EN, instructions=SCORE_EN, criteria=RUBRIC_EN))


def questions(selected):
    return {f'fit_{eid}': dict(type='score', criteria=RUBRIC_EN,
        instructions=COMMON_RULES_EN+f'The target expert is {eid}; its card is in selected_experts. '+SCORE_EN)
        for eid in selected}


class FitScorer(Router):
    def scores(self, request, selected):
        state = dict(request=request, selected_experts=[self.cards[eid] for eid in selected])
        batches = []; current = {}
        for key, question in questions(selected).items():
            if not self.backend.fits(state, {key: question}):
                raise ValueError('Full selected set exceeds per-question context')
            if current and (len(current) >= 16 or not self.backend.fits(state, {**current, key: question})):
                batches.append(current); current = {}
            current[key] = question
        if current: batches.append(current)
        answers = {}
        for batch in batches: answers.update(self.ask(state, batch, 'score'))
        return {eid: answers[f'fit_{eid}']['score'] for eid in selected}


class FitScoreRouter(DPPScoreRouter):
    def __init__(self, backend, cards, kernel, expert_ids):
        super().__init__(backend, cards, kernel, expert_ids)
        self.scorer = FitScorer(backend, self.cards)

    def route(self, request, probabilities):
        decision = super().route(request, probabilities)
        decision.update(algorithm_version=VERSION, rubric_id=RUBRIC_ID,
            score_scope='Independent target task and output-contract fit from request and public descriptions; no uniqueness reward or overlap penalty')
        return decision


def decision_weights(decision, metadata):
    if decision.get('algorithm_version') != VERSION or decision.get('rubric_id') != RUBRIC_ID:
        raise ValueError('Expected the frozen task/output suitability Score version')
    # Reuse only the established membership/coefficient/asset checks, without
    # modifying the old protocol, old module constants, or the caller's record.
    compatible = dict(decision, algorithm_version=OLD_VERSION)
    return original_decision_weights(compatible, metadata)
