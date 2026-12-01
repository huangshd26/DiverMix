"""Fixed membership, isolated rubric, no label leakage and unchanged coefficients."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from jev_dpp_fit_score_router import FitScoreRouter, decision_weights, RUBRIC_EN, SCORE_EN, RUBRIC_ID
from jev_semantic_router import RUBRIC_EN as OLD_RUBRIC


class Backend:
    def __init__(self, values): self.values, self.calls = values, []
    def fits(self, state, questions): return True
    def ask(self, state, questions, phase):
        assert phase == 'score'
        self.calls.append(copy.deepcopy((state, questions)))
        return {key: {'score': self.values[key.removeprefix('fit_')]} for key in questions}


class FitScoreTests(unittest.TestCase):
    def fixture(self, values=None):
        ids = ['z', 'b', 'a']; cards = {e: dict(expert_id=e, description='Public description '+e, gold='MUST NOT SEND') for e in ids}
        b = Backend(values or {'a': 3., 'b': 1.})
        return FitScoreRouter(b, cards, np.eye(3), ids), b

    def test_only_rubric_changes_not_membership_or_mapping(self):
        r, backend = self.fixture(); p = {'z': 0., 'b': .2, 'a': .8}
        selected = r.select(p); d = r.route('Return one option letter only.', p)
        self.assertEqual(d['dpp'], selected)
        self.assertEqual(d['weights'], {'b': .25, 'a': .75})
        self.assertEqual(d['rubric_id'], RUBRIC_ID)
        state, q = backend.calls[0]
        self.assertEqual(set(state), {'request', 'selected_experts'})
        self.assertTrue(all(set(c) == {'expert_id', 'description'} for c in state['selected_experts']))
        self.assertEqual(set(q), {'fit_b', 'fit_a'})
        self.assertTrue(all(v['criteria'] == RUBRIC_EN for v in q.values()))
        self.assertNotEqual(RUBRIC_EN, OLD_RUBRIC)
        self.assertIn('do not reward uniqueness', SCORE_EN)
        self.assertIn('output representation', SCORE_EN)

    def test_zero_does_not_delete_and_all_zero_equal_fallback(self):
        for values, expected in [({'a': 0., 'b': 4.}, {'b': 1., 'a': 0.}),
                                 ({'a': 0., 'b': 0.}, {'b': .5, 'a': .5})]:
            r, backend = self.fixture(values); d = r.route('Request', {'z': 0., 'b': .2, 'a': .8})
            self.assertEqual(d['selected_expert_ids'], ['b', 'a']); self.assertEqual(d['weights'], expected)
            self.assertEqual(len(backend.calls), 1)

    def test_batches_keep_the_full_set(self):
        ids = ['e'+str(i) for i in range(19)]; backend = Backend({e: 3. for e in ids})
        cards = {e: dict(expert_id=e, description='Capability') for e in ids}
        d = FitScoreRouter(backend, cards, np.eye(19), ids).route('Request', {e: 1/19 for e in ids})
        self.assertEqual(d['k'], 19); self.assertEqual([len(q) for _, q in backend.calls], [16, 3])
        self.assertTrue(all(len(state['selected_experts']) == 19 for state, _ in backend.calls))

    def test_composition_rejects_wrong_rubric_and_preserves_record(self):
        r, _ = self.fixture(); d = r.route('Request', {'z': 0., 'b': .2, 'a': .8})
        meta = dict(pool_sha256='p', cards_sha256='c', kernel_sha256='k', local_indices={'z': 0, 'b': 1, 'a': 2})
        d.update({k: meta[k] for k in ['pool_sha256', 'cards_sha256', 'kernel_sha256']}); before = copy.deepcopy(d)
        self.assertEqual(decision_weights(d, meta), ([1, 2], [.25, .75])); self.assertEqual(d, before)
        d['rubric_id'] = 'old-rubric'
        with self.assertRaises(ValueError): decision_weights(d, meta)


if __name__ == '__main__': unittest.main()
