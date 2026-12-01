"""Floor formula, endpoint equivalence, zero support, exact small MAP and raw-p fusion."""
import itertools
import math
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from parameter_dpp_quality_floor import quality_squared, select
from choice_dpp_r16_prob_routing import select as old_select


class QualityFloorTests(unittest.TestCase):
    def test_beta_one_reproduces_legacy_selection(self):
        p = {'b': .08, 'a': .9, 'c': .02}
        ids = ['c', 'b', 'a']
        K = np.array([[1., .1, .2], [.1, 1., .3], [.2, .3, 1.]])
        old, new = old_select(p, K, ids), select(p, K, ids, beta=1.)
        for key in ['indices', 'expert_ids', 'weights', 'greedy', 'refined', 'logdet']:
            self.assertEqual(old[key], new[key])

    def test_floor_recovers_low_probability_without_reviving_zero(self):
        p = {'a': .9, 'b': .08, 'c': .02, 'zero': 0.}
        r = select(p, np.eye(4), list(p), beta=.9)
        self.assertEqual(r['indices'], [0, 1, 2])
        self.assertGreater(min(r['quality_squared']), 1.)
        np.testing.assert_allclose(r['weights'], [.9, .08, .02], atol=1e-15, rtol=0)
        self.assertEqual(select(p, np.eye(4), list(p), beta=1.)['indices'], [0, 1])

    def test_diagonal_cutoff_boundary_and_monotone_quality(self):
        p = np.array([.97, .02, .01])
        self.assertLess(quality_squared(p, .95)[2], 1.)
        self.assertGreater(min(quality_squared(p, 15/16)), 1.)
        q_prev = quality_squared(p, 1.)
        for beta in [.98, .95, 15/16, .9, 0.]:
            q = quality_squared(p, beta)
            self.assertTrue(np.all(q >= q_prev-1e-14))
            self.assertAlmostEqual(q[0], 16.)
            q_prev = q
        np.testing.assert_array_equal(q_prev, [16., 16., 16.])

    def test_geometry_can_still_remove_exact_duplicate(self):
        r = select({'a': .8, 'b': .2}, np.ones((2, 2)), ['a', 'b'], beta=.9)
        self.assertEqual(r['indices'], [0])
        self.assertEqual(r['weights'], [1.])
        self.assertGreater(min(r['quality_squared']), 1.)

    def test_small_objective_matches_independent_formula_and_exact_map(self):
        p = {'a': .8, 'b': .12, 'c': .08}
        K = np.array([[1., .8, .1], [.8, 1., .2], [.1, .2, 1.]])
        for beta in [1., .95, .9, 0.]:
            r = select(p, K, list(p), beta=beta)
            q = np.sqrt([16*((1-beta)+beta*(value/.8)) for value in p.values()])
            L = q[:, None]*K*q[None, :]
            _, observed = np.linalg.slogdet(L[np.ix_(r['indices'], r['indices'])])
            objectives = [0.]
            for k in range(1, 4):
                for S in itertools.combinations(range(3), k):
                    sign, value = np.linalg.slogdet(L[np.ix_(S, S)])
                    if sign > 0: objectives.append(value)
            self.assertAlmostEqual(r['logdet'], observed, places=12)
            self.assertAlmostEqual(r['logdet'], max(objectives), places=12)

    def test_invalid_parameters_and_identity_fail_closed(self):
        for beta in [-.1, 1.1, float('nan'), float('inf'), True]:
            with self.assertRaises(ValueError): select({'a': 1.}, [[1.]], ['a'], beta=beta)
        for p in [[], [0.], [-1.], [float('nan')]]:
            with self.assertRaises(ValueError): quality_squared(p, .9)
        with self.assertRaises(ValueError): select({'a': 1.}, [[1.]], ['b'], beta=.9)
        with self.assertRaises(ValueError): select({'a': .9}, [[1.]], ['a'], beta=.9)


if __name__ == '__main__':
    unittest.main()
