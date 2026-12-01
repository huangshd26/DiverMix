"""Meaningful controls for fixed DPP membership, conditional scoring and activation."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from jev_dpp_score_router import DPPScoreRouter, score_weights
from jev_dpp_score_composition import activate_decision, decision_weights
from jev_semantic_backend import JevBackend
from jev_semantic_router import RUBRIC_EN
from parameter_dpp_quality_floor import select as floor_select


class Backend:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def fits(self, state, questions):
        return True

    def ask(self, state, questions, phase):
        if phase != 'score':
            raise AssertionError('Unexpected Choice or Noul API call')
        self.calls.append(copy.deepcopy((state, questions)))
        return {key: {'score': self.scores[key.removeprefix('responsibility_')]}
                for key in questions}


def fixture(scores=None):
    ids = ['zero', 'b', 'a']
    cards = {eid: dict(expert_id=eid, description='Public capability '+eid, offline_answer='must not be sent')
             for eid in ids}
    backend = Backend(scores or {'a': 3., 'b': 1.})
    return DPPScoreRouter(backend, cards, np.eye(3), ids), backend, {'zero': 0., 'b': .2, 'a': .8}


def executable(decision):
    meta = dict(pool_sha256='pool', cards_sha256='cards', kernel_sha256='kernel',
                local_indices={'zero': 0, 'b': 1, 'a': 2})
    decision.update({key: meta[key] for key in ['pool_sha256', 'cards_sha256', 'kernel_sha256']})
    return meta


class DPPScoreTests(unittest.TestCase):
    def test_exact_dpp_set_and_score_only_coefficients(self):
        router, backend, p = fixture()
        d = router.route('Original request', p)
        control = floor_select(p, np.eye(3), ['zero', 'b', 'a'], beta=.95)
        self.assertEqual(d['dpp']['indices'], control['indices'])
        self.assertEqual(d['dpp']['refined'], control['refined'])
        self.assertEqual(d['weights'], {'b': .25, 'a': .75})
        self.assertEqual(d['k'], 2)
        self.assertEqual(len(backend.calls), 1)
        state, questions = backend.calls[0]
        self.assertEqual(state['request'], 'Original request')
        self.assertEqual([c['expert_id'] for c in state['selected_experts']], ['b', 'a'])
        self.assertTrue(all(set(c) == {'expert_id', 'description'} for c in state['selected_experts']))
        self.assertTrue(all(q['criteria'] == RUBRIC_EN for q in questions.values()))

    def test_score_zero_keeps_member_without_rescoring(self):
        router, backend, p = fixture({'a': 0., 'b': 4.})
        d = router.route('Request', p)
        self.assertEqual(d['selected_expert_ids'], ['b', 'a'])
        self.assertEqual(d['weights'], {'b': 1., 'a': 0.})
        self.assertEqual((d['k'], d['nonzero_weight_k']), (2, 1))
        self.assertEqual(len(backend.calls), 1)
        meta = executable(d)
        self.assertEqual(decision_weights(d, meta), ([1, 2], [1., 0.]))

    def test_all_zero_equal_fallback_keeps_set(self):
        router, backend, p = fixture({'a': 0., 'b': 0.})
        d = router.route('Request', p)
        self.assertEqual(d['weights'], {'b': .5, 'a': .5})
        self.assertEqual(d['weight_fallback_reason'], 'all_scores_zero_equal')
        self.assertIsNone(d['fallback_reason'])
        self.assertEqual(decision_weights(d, executable(d)), ([1, 2], [.5, .5]))

    def test_single_member_is_scored_and_normalized(self):
        router, backend, _ = fixture({'a': 2.84})
        d = router.route('Request', {'zero': 0., 'b': 0., 'a': 1.})
        self.assertEqual(d['weights'], {'a': 1.})
        self.assertEqual(len(backend.calls), 1)

    def test_batches_see_whole_set(self):
        ids = ['e'+str(i).zfill(2) for i in range(19)]
        backend = Backend({eid: 2. for eid in ids})
        cards = {eid: dict(expert_id=eid, description='Declared capability') for eid in ids}
        d = DPPScoreRouter(backend, cards, np.eye(19), ids).route('Request', {eid: 1/19 for eid in ids})
        self.assertEqual(d['k'], 19)
        self.assertEqual([len(q) for s, q in backend.calls], [16, 3])
        self.assertTrue(all(len(s['selected_experts']) == 19 for s, q in backend.calls))

    def test_invalid_scores_and_missing_members_raise(self):
        for score in [True, -1., 4.01, float('nan'), float('inf')]:
            with self.subTest(score=score), self.assertRaises(ValueError):
                score_weights(['a'], {'a': score})
        with self.assertRaises(ValueError): score_weights(['a', 'b'], {'a': 2.})
        with self.assertRaises(ValueError): score_weights(['a'], {'a': 2., 'foreign': 3.})

    def test_invalid_kernel_and_identity_rejected(self):
        cards = {i: dict(expert_id=i, description='capability') for i in ['a', 'b']}
        for kernel in [np.array([[1., 2.], [2., 1.]]), np.array([[1., 0.], [1., 1.]]), np.eye(3)]:
            with self.assertRaises(ValueError): DPPScoreRouter(None, cards, kernel, ['a', 'b'])

    def test_api_error_is_not_a_semantic_fallback(self):
        router, backend, p = fixture()
        def error(*args): raise RuntimeError('Transport failure')
        backend.ask = error
        with self.assertRaisesRegex(RuntimeError, 'Transport failure'): router.route('Request', p)

    def test_tampered_composition_rejected_and_native_sum_activated(self):
        router, _, p = fixture()
        d = router.route('Request', p)
        meta = executable(d)
        class Runtime:
            def activate(self, indices, weights, fusion):
                self.called = (indices, weights, fusion)
            def check_activation(self, indices, weights):
                self.checked = (indices, weights)
        runtime = Runtime()
        self.assertEqual(activate_decision(runtime, d, meta), ([1, 2], [.25, .75]))
        self.assertEqual(runtime.called, ([1, 2], [.25, .75], False))
        for key, value in [('weights', {'a': .5, 'b': .5}), ('kernel_sha256', 'other'),
                           ('selected_expert_ids', ['a']), ('nonzero_weight_k', 1)]:
            changed = copy.deepcopy(d); changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): decision_weights(changed, meta)

    def test_backend_cache_replay_preserves_full_score_response(self):
        router, recording, p = fixture()
        original = router.route('Request', p)
        state, questions = recording.calls[0]
        raw = dict(model='test-model', usage=dict(input_tokens=1, output_tokens=1), answers={
            key: dict(type='score', score=recording.scores[key.removeprefix('responsibility_')],
                      probabilities={str(i): .2 for i in range(5)}, confidence=.8)
            for key in questions})
        from jev_semantic_router import atomic, digest
        class Budget:
            def fits(self, state, questions): return True
        with tempfile.TemporaryDirectory() as temp:
            namespace = 'isolated-test'
            payload = dict(state=state, questions=questions)
            signature = digest(dict(namespace=namespace, payload=payload))
            atomic(Path(temp)/(signature+'.json'), dict(namespace=namespace, payload=payload, response=raw))
            backend = JevBackend(None, temp, namespace, Budget(), replay_only=True)
            replay = DPPScoreRouter(backend, router.cards, np.eye(3), router.expert_ids).route('Request', p)
            self.assertEqual(original, replay)
            self.assertTrue(backend.references[0]['cached'])
            self.assertEqual(json.loads((Path(temp)/(signature+'.json')).read_text())['response'], raw)


if __name__ == '__main__':
    unittest.main()
