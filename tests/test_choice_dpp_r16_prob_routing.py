"""Conditional probability weights, stable expert alignment, unchanged DPP subsets."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from choice_dpp_r16_prob_routing import select
from choice_dpp_r16_routing import select as select_equal


class ConditionalChoiceTests(unittest.TestCase):
    def test_subset_renormalization_and_relative_weights(self):
        p = {'a': .9, 'b': .08, 'c': .02}
        r = select(p, np.eye(3), list(p))
        self.assertEqual(r['indices'], [0, 1])
        self.assertAlmostEqual(r['selected_choice_mass'], .98)
        np.testing.assert_allclose(r['weights'], [.9/.98, .08/.98], rtol=0, atol=1e-15)
        self.assertAlmostEqual(sum(r['weights']), 1)
        self.assertAlmostEqual(r['weights'][0]/r['weights'][1], .9/.08)
        equal = select_equal(p, np.eye(3), list(p))
        for key in ['indices', 'expert_ids', 'k', 'candidates', 'greedy', 'refined', 'logdet']:
            self.assertEqual(r[key], equal[key])
        self.assertNotEqual(r['weights'], equal['weights'])

    def test_registry_order_and_zero_probability(self):
        p = {'a': .8, 'b': .2, 'c': 0}
        r = select(p, np.eye(3), ['c', 'a', 'b'])
        self.assertEqual(r['indices'], [1, 2])
        self.assertEqual(r['expert_ids'], ['a', 'b'])
        np.testing.assert_allclose(r['weights'], [.8, .2], rtol=0, atol=1e-15)

    def test_single_selected_expert_gets_unit_weight(self):
        r = select({'a': .6, 'b': .4}, np.ones((2, 2)), ['a', 'b'])
        self.assertEqual(r['indices'], [0])
        self.assertEqual(r['weights'], [1.])
        self.assertEqual(r['selected_choice_mass'], .6)

    def test_invalid_distribution_is_rejected(self):
        with self.assertRaises(ValueError):
            select({'a': .8}, [[1.]], ['a'])


if __name__ == '__main__':
    unittest.main()
