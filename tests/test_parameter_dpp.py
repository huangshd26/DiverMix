"""Mathematical and failure-mode checks for variable-cardinality DPP."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from parameter_dpp import greedy_map, exact_map


class ParameterDPPTests(unittest.TestCase):
    def test_empty_and_scale_boundary(self):
        self.assertEqual(greedy_map([], np.empty((0, 0)))['k'], 0)
        for rho in [.5, 1]:
            self.assertEqual(greedy_map([1], [[1]], rho=rho)['k'], 0)
        self.assertEqual(greedy_map([1], [[1]], rho=1.5)['k'], 1)

    def test_duplicates_and_opposites(self):
        for sign in [-1, 1]:
            result = greedy_map([.6, .4], [[1, sign], [sign, 1]])
            self.assertEqual(result['selected'], [0])

    def test_diagonal_is_probability_threshold(self):
        p = np.array([.5, .3, .15, .05])
        for rho in [1.5, 4, 16]:
            result = greedy_map(p, np.eye(4), rho=rho)
            self.assertEqual(result['selected'], np.flatnonzero(rho*p/p.max() > 1+1e-10).tolist())

    def test_global_linear_dependence(self):
        phi = np.array([[1., 0], [0, 1], [2**-.5, 2**-.5]])
        result = greedy_map([1, 1, 1], phi@phi.T, rho=8)
        self.assertEqual(result['k'], 2)

    def test_probability_scale_and_feature_sign_invariance(self):
        rng = np.random.default_rng(17)
        phi = rng.normal(size=(8, 6)); phi /= np.linalg.norm(phi, axis=1)[:, None]
        K = phi@phi.T; p = rng.uniform(.01, 1, 8)
        expected = greedy_map(p, K)
        self.assertEqual(expected['selected'], greedy_map(p*19, K)['selected'])
        signs = np.array([1, -1]*4)
        self.assertEqual(expected['selected'], greedy_map(p, signs[:, None]*K*signs[None, :])['selected'])

    def test_objective_oracle_and_marginal_trace(self):
        rng = np.random.default_rng(42)
        for _ in range(5):
            phi = rng.normal(size=(7, 5)); phi /= np.linalg.norm(phi, axis=1)[:, None]
            K = phi@phi.T; p = rng.uniform(.01, 1, 7)
            result = greedy_map(p, K); oracle = exact_map(p, K)
            self.assertLessEqual(result['logdet'], oracle['logdet']+1e-8)
            q = np.sqrt(4*p/p.max()); L=q[:,None]*K*q[None,:]
            sign, value = np.linalg.slogdet(L[np.ix_(result['selected'], result['selected'])])
            self.assertGreater(sign, 0)
            self.assertAlmostEqual(result['logdet'], value)

    def test_invalid_inputs(self):
        for p, K in [([0], [[1]]), ([float('nan')], [[1]]), ([1,1], [[1,2],[2,1]]),
                     ([1], [[2]]), ([1,1], [[1,.2],[.1,1]])]:
            with self.assertRaises(ValueError): greedy_map(p,K)


if __name__ == '__main__': unittest.main()
