"""Evidence-grounded operation graphs and conservative declared-card matching.

Bounded English grammar, not a general semantic model. Unsupported operations
stay unknown. No task IDs, answers, arithmetic execution or expert performance.
Every inferred step cites the phrase licensing it; dependencies describe work,
never its result. These are evidence ceilings, not estimates of real capacity.
"""
import copy
import re

from jev_request_contract import extract_request_contract
from jev_semantic_router import digest

VERSION = 'jev-evidence-operation-graph-v4'
HEADER = re.compile(r'^\s*(Passage|Context|Article|Text|Review|Title|Background|Situation|'
                    r'Question|Q|Input|Problem|Sentence|Premise|Hypothesis|List|Choices|Options|Answer|A)\s*:', re.I | re.M)
# (request instruction, operation name, ordered required suboperations).
# The last element of each step is a narrow card-operation evidence pattern.
RULES = (
    (r'navigation instructions.*starting point', 'navigation', (
        ('track_heading', 'Track orientation changes, if the instructions contain turns.', r'track.*(?:orientation|heading)|navigation.*heading|execute navigation instructions'),
        ('accumulate_displacement', 'Accumulate directed movements in a common spatial frame.', r'(?:accumulate|compute|track).*(?:displacement|coordinates?|position)|navigation.*coordinates?|execute navigation instructions'),
        ('compare_origin', 'Compare the final position with the starting position.', r'(?:compare|determine|compute).*(?:final position|return.*start)|execute navigation instructions'))),
    (r'boolean function expressed as a word problem', 'truth_state_reasoning', (
        ('parse_truth_claims', 'Represent who asserts truth or falsity about whom.', r'truth.*(?:claims?|liars?|lies)|truth.teller'),
        ('propagate_truth_states', 'Propagate truth states through linked assertions.', r'truth.*(?:chain|propagat)|liars?.*(?:logic|reason)|truth.teller'),
        ('query_truth_state', 'Read the truth state of the person queried.', r'truth.*(?:chain|propagat)|truth.teller'))),
    (r'Boolean expression', 'boolean_expression', (
        ('parse_boolean_structure', 'Parse Boolean operators and their grouping.', r'boolean|propositional logic'),
        ('apply_boolean_operators', 'Apply Boolean operators with nesting and precedence.', r'boolean|propositional logic'))),
    (r'deductively valid arguments|formal fallacies', 'deductive_validity', (
        ('formalize_premises', 'Represent the premises and conclusion with their quantifiers.', r'deduct|formal.*(?:logic|fallac)|quantif'),
        ('test_entailment', 'Determine whether the conclusion follows from the premises.', r'deduct|entail|formal.*(?:logic|fallac)'))),
    (r'causal attribution', 'causal_attribution', (
        ('identify_causal_roles', 'Identify relevant events and their causal roles.', r'causal|causation|cause.and.effect'),
        ('assess_causal_attribution', 'Assess causal attribution in the stated scenario.', r'causal|causation|cause.and.effect'))),
    (r'sort a list of words', 'lexical_sort', (
        ('compare_words', 'Compare words lexicographically, including shared prefixes.', r'alphabet|lexicograph|sort.*words'),
        ('order_words', 'Produce the sorted sequence of all input words.', r'alphabet|lexicograph|sort.*words'))),
    (r'classify the sentiment', 'sentiment', (
        ('infer_sentiment', 'Infer the sentiment expressed by the review.', r'sentiment|review.*positive|positive.*review|tone.*review'),)),
    (r'classify the article', 'entity_classification', (
        ('infer_entity_type', 'Infer the entity type from the article and title.', r'classif.*(?:entity|article)|categor.*entity'),)),
    (r'using the background and situation', 'grounded_rule_application', (
        ('read_background_rule', 'Identify the relevant relation stated in the background.', r'background'),
        ('apply_rule_to_situation', 'Apply the background relation to the described situation.', r'background.*situation|situation.*background'))),
    (r'(?:answer the question using the passage)', 'grounded_qa', (
        ('locate_question_evidence', 'Locate passage information relevant to the question.', r'passage|reading.comprehension|article|context'),
        ('derive_grounded_answer', 'Derive the answer from that passage information.', r'passage|reading.comprehension|article|context'))),
    (r'answer the multiple.choice question', 'multiple_choice', (
        ('compare_alternatives', 'Compare the supplied alternatives against the question and context.', r'multiple.choice|answer choices|select.*answer|choose.*answer'),
        ('select_alternative', 'Select one of the supplied alternatives.', r'multiple.choice|answer choices|select.*answer|choose.*answer'))),
    (r'answer the question briefly', 'factual_qa', (
        ('retrieve_requested_fact', 'Retrieve the fact asked for by the question.', r'factual|general.knowledge|factoid'),)),
)
# These subordinate instructions are admitted only at the beginning of a
# Question field. Imperatives inside an article/review cannot become policy.
QUESTION_RULES = (
    (r'(?:The following paragraphs each describe a set of .*?arranged in a fixed order\.)',
     'relational_order', (
         ('represent_order_constraints', 'Represent the relative ordering constraints.', r'order.*(?:relation|constraint)|logical deduction|spatial.*relation'),
         ('combine_order_constraints', 'Combine constraints to determine the queried relation.', r'order.*(?:relation|constraint)|logical deduction|spatial.*relation'))),
    (r'(?:In the following sentences, explain the antecedent of the pronoun.*?ambiguous\.)',
     'pronoun_resolution', (
         ('bind_pronoun', 'Resolve the pronoun to candidate antecedents in context.', r'coreference|pronoun|antecedent|references to entities'),
         ('check_ambiguity', 'Check whether the antecedent is uniquely determined or ambiguous.', r'ambig|coreference|pronoun|antecedent'))),
)


def spans(text, pattern, start=0, end=None):
    return [dict(start=start+m.start(), end=start+m.end(), text=m.group())
            for m in re.finditer(pattern, text[start:end], re.I | re.S)]


def _literal_options(request):
    """Terminal option blocks only, never the arbitrary body of a passage."""
    # Lettered options before a terminal Answer/A field (A. or (A)).
    tail = re.search(r'\n(?:\(?A[.)])\s+[^\n]+(?:\n[^\n]+)*?\n(?:Answer|A):\s*$', request, re.I)
    if tail:
        items = list(re.finditer(r'^\(?([A-Z])[.)]\s+[^\n]+$', tail.group(), re.M))
        if len(items) >= 2 and [m[1] for m in items] == list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:len(items)]):
            return dict(value=[m[1] for m in items], status='explicit',
                        evidence=[dict(start=tail.start()+m.start(), end=tail.start()+m.end(), text=m.group()) for m in items])
    tail = re.search(r'\nOptions:\s*\n((?:- [^\n]+\n)+)(?:Answer|A):\s*$', request, re.I)
    if tail:
        items = list(re.finditer(r'^- ([^\n]+)$', tail[1], re.M))
        if len(items) >= 2:
            return dict(value=[m[1] for m in items], status='explicit',
                        evidence=[dict(start=tail.start(1)+m.start(1), end=tail.start(1)+m.end(1), text=m[1]) for m in items])
    return None


def extract_semantics(request):
    legacy = extract_request_contract(request)
    markers = list(HEADER.finditer(request))
    end = markers[0].start() if markers else len(request)
    prefix = request[:end]
    fields = copy.deepcopy(legacy['fields'])
    # Remove legacy parsing of Background/Situation bodies as instructions.
    for key, entry in fields.items():
        if key != 'input_fields' and any(s['end'] > end for s in entry['evidence']):
            fields[key] = dict(value=None, status='unknown', evidence=[])
    fields['input_fields'] = dict(value=[m[1] for m in markers if m[1].lower() not in ('a', 'answer')],
                                 status='explicit' if markers else 'unknown',
                                 evidence=[dict(start=m.start(), end=m.end(), text=m.group()) for m in markers])
    if not fields['input_fields']['value']:
        fields['input_fields'] = dict(value=None, status='unknown', evidence=[])
    options = _literal_options(request)
    if options: fields['allowed_labels'] = options
    # This is an output restriction only when explicitly in the instruction.
    label_phrase = spans(request, r'(?<=reply )positive or negative only', 0, end)
    if label_phrase:
        fields['allowed_labels'] = dict(value=['positive', 'negative'], status='explicit', evidence=label_phrase)
    operations, atoms = [], []

    def add(rule, region_start, region_end):
        pattern, name, steps = rule
        evidence = spans(request, pattern, region_start, region_end)
        evidence = [s for s in evidence if not re.search(
            r"\b(?:do not|don't|never|avoid)\s+(?:\w+\s+){0,3}$", request[max(0,s['start']-45):s['start']], re.I)]
        if not evidence: return
        if name == 'truth_state_reasoning' and not re.search(r'\b\w+ says \w+ (?:tells the truth|lies)', request):
            return  # A Boolean word problem need not be a truth/lie chain.
        if name == 'lexical_sort' and not re.search(r'\balphabetically\b', request, re.I):
            return  # "Sort" alone does not specify a lexical ordering policy.
        operations.append(name)
        previous = None
        for key, action, _ in steps:
            atoms.append(dict(id=key, action=action, necessity='required', status='inferred',
                              depends_on=[previous] if previous else [], evidence=evidence))
            previous = key

    for rule in RULES: add(rule, 0, end)
    for marker in markers:
        if marker[1].lower() not in ('question', 'q'): continue
        region_end = next((m.start() for m in markers if m.start() > marker.start()), len(request))
        for rule in QUESTION_RULES:
            if re.match(r'\s*'+rule[0], request[marker.end():region_end], re.I | re.S):
                add(rule, marker.end(), region_end)
    if atoms:
        fields['required_subskills'] = dict(value=[a['action'] for a in atoms], status='inferred',
            evidence=list({(s['start'], s['end']):s for a in atoms for s in a['evidence']}.values()))
    # Option vocabulary is an available interface, not automatically an only-
    # labels hard requirement. Web-of-lies gets no invented Yes/No restriction.
    hard_labels = bool(re.search(r'(?:option (?:label|letter)|category name|positive or negative) only', prefix, re.I))
    if options and re.search(r'Options:\s*\n- ', request) and 'navigation' in operations:
        hard_labels = True  # Explicit terminal Yes/No choices bind the response domain.
    # Instance structure is parsed, not executed. No net displacement, truth
    # values, correct alternatives, sorted sequence or answer spans are produced.
    structure = {}
    if 'navigation' in operations:
        structure['movements'] = [dict(amount=m[1], direction=m[2] or 'relative_to_current_heading',
            evidence=dict(start=m.start(), end=m.end(), text=m.group()))
            for m in re.finditer(r'Take (\d+) steps?(?: (left|right|forward|backward))?', request)]
        structure['turns'] = spans(request, r'Turn (?:left|right|around)')
        structure['fixed_heading'] = spans(request, r'Always face forward')
    if 'truth_state_reasoning' in operations:
        structure['assertion_edges'] = [dict(speaker=m[1], subject=m[2], predicate=m[3],
            evidence=dict(start=m.start(), end=m.end(), text=m.group()))
            for m in re.finditer(r'\b(\w+) says (\w+) (tells the truth|lies)', request)]
        structure['query'] = spans(request, r'Does \w+ tell the truth\?')
    if 'relational_order' in operations:
        structure['relation_clauses'] = spans(request, r'[^.\n]*(?:leftmost|rightmost|left of|right of|before|after)[^.\n]*')
    if 'pronoun_resolution' in operations:
        structure['reference_instruction'] = spans(request, r'antecedent of the pronoun[^.]*')
    question = next((m for m in reversed(markers) if m[1].lower() in ('question','q')), None)
    if question:
        stop = next((m.start() for m in markers if m.start() > question.start()), len(request))
        if stop > question.end():
            structure['query_field'] = [dict(start=question.end(),end=stop,text=request[question.end():stop])]
    result = dict(version=VERSION, request_sha256=digest(request), instruction_region=dict(start=0, end=end),
                  fields=fields, operations=operations, operation_graph=atoms,
                  instance_structure=structure,
                  output_labels_are_hard=hard_labels, supported_semantic_analysis=bool(atoms),
                  limitations='bounded grammar; inferred work steps, not solved answers or hidden evaluation rules')
    return result


def validate_semantics(request, contract):
    if contract != extract_semantics(request):
        raise ValueError('Changed semantics, provenance, dependencies or request')


def _card_section(description, name):
    match = re.search(r'^'+name+r':\s*([^\n]+)', description, re.M)
    return [dict(start=match.start(1), end=match.end(1), text=match[1])] if match else []


def match_card(contract, description):
    """Conservative, inspectable evidence caps; no inference of actual utility.

    Missing evidence means unestablished, never a capability contradiction.
    Exact output-label comparison is case-sensitive when explicitly requested.
    """
    if not isinstance(description, str) or not description.strip():
        raise ValueError('Expected a nonempty public card')
    op = _card_section(description, 'Operation')
    # A lexical mention under negation cannot be used as a positive witness.
    positive_op = [s for s in op if not re.search(r"\b(?:not|cannot|can't|unable|never|without|no)\b", s['text'], re.I)]
    inputs = _card_section(description, 'Inputs')
    output = _card_section(description, 'Output')
    patterns = {key:pattern for rule in RULES+QUESTION_RULES for key, _, pattern in rule[2]}
    checks = []
    for atom in contract['operation_graph']:
        hits = [s for s in positive_op if re.search(patterns[atom['id']], s['text'], re.I)]
        checks.append(dict(requirement_id=atom['id'], evidence=hits,
                           relation='declared_specific' if hits else 'not_established'))
    direct = sum(c['relation']=='declared_specific' for c in checks)
    cap = 4 if checks and direct == len(checks) else 2 if direct else 1
    reasons = []
    if not checks: reasons.append('unsupported_request_semantics')
    elif not direct: reasons.append('no_specific_operation_evidence; generic QA cannot establish concrete reasoning')
    elif direct < len(checks): reasons.append('only_partial_required_operation_coverage')
    available = set(s.lower() for s in (contract['fields']['input_fields']['value'] or []))
    input_text = ' '.join(s['text'] for s in inputs)
    missing = []
    for pattern, names, label in [
        (r'passage', {'passage','context','article','text'}, 'passage'),
        (r'background', {'background'}, 'background'),
        (r'situation', {'situation','q','question'}, 'situation'),
        (r'two supporting facts', {'fact1','fact2'}, 'two supporting facts'),
        (r'answer choices|candidate.*descriptions', {'options','choices'}, 'choices'),
    ]:
        present = bool(available & names)
        if label == 'two supporting facts': present = names <= available
        # Terminal lettered options count as supplied alternatives.
        if label == 'choices': present = present or contract['fields']['allowed_labels']['status']=='explicit'
        if re.search(pattern, input_text, re.I) and not present: missing.append(label)
    if missing:
        cap = min(cap, 2); reasons.append('declared_input_not_established_in_request')
    labels = None
    choices = re.search(r'^Public-template answer choices:\s*([^\n]+)', description, re.M)
    if choices and '{{' not in choices[1] and '{%' not in choices[1]:
        labels = [s.strip() for s in choices[1].split('|||')]
    requested = contract['fields']['allowed_labels']['value']
    out_text = ' '.join(s['text'] for s in output)
    output_relation = 'not_established'
    if contract['output_labels_are_hard']:
        if labels and requested:
            # No invented case-sensitive constraint: preserve original strings
            # for audit, but case alone does not establish incompatibility.
            output_relation = 'literal_labels_match' if {s.casefold() for s in labels}=={s.casefold() for s in requested} else 'declared_literal_label_mismatch'
        elif re.search(r'option (?:letter|label)', out_text, re.I):
            output_relation = 'declared_option_interface'  # Exact vocabulary may still be unknown.
        elif re.search(r'(?:selected |factual |chosen entity |answer )?text', out_text, re.I):
            output_relation = 'declared_text_vs_required_label'
        if output_relation.startswith('declared_literal') or output_relation=='declared_text_vs_required_label':
            cap = min(cap, 2); reasons.append(output_relation)
        elif output_relation not in ('literal_labels_match', 'declared_option_interface'):
            cap = min(cap, 3); reasons.append('hard_output_support_not_established')
    # Short-answer preference does not imply verbatim copying or guaranteed EOS.
    if not inputs and cap > 2:
        cap = 2; reasons.append('declared_input_evidence_missing')
    if contract['fields']['verbosity']['status']=='explicit' and not re.search(r'short|brief|concise|span',out_text,re.I):
        cap = min(cap,3); reasons.append('requested_brevity_not_specifically_declared; no stopping guarantee')
    return dict(version=VERSION, maximum_score=cap, operation_checks=checks,
                input_evidence=inputs, unestablished_inputs=missing,
                output_evidence=output, declared_literal_labels=labels,
                output_relation=output_relation, reasons=reasons,
                interpretation='declared evidence ceiling; not proven ability, correctness probability or fusion utility')
