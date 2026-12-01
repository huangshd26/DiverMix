"""Independent scoring dispatch for replaced20-v1; frozen old scorers stay intact."""
from logo193_scoring import QA as OLD_QA, load_scorer

QA = set(OLD_QA) | {'ropes'}
SCORER = load_scorer()
# load_scorer creates a private namespace; this does not mutate the old SCORER.
SCORER.__globals__['EVAL_METHOD_DICT'].update(ropes='em_multi', dbpedia_14='em')


def score(decoded, completion, task):
    first = (decoded.strip().splitlines() or [''])[0]
    if task.split('.')[0] in QA:
        assert isinstance(completion, list) and completion
        primary = SCORER(first, completion[:1], task)
        sensitivity = SCORER(first, completion, task)
    else:
        assert isinstance(completion, str) and completion
        primary = sensitivity = SCORER(first, completion, task)
    return dict(primary=primary, all_alias_sensitivity=sensitivity, scored_text=first)
