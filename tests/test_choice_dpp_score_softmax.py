"""Raw-score ratios, temperature, zero grades and adapter identity alignment."""
from pathlib import Path
import math
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from choice_dpp_score_softmax import coefficients


class SoftmaxScoreTests(unittest.TestCase):
    def test_raw_scores_not_linearly_normalized_scores(self):
        w = coefficients(['a', 'b'], {'a': .2, 'b': .1}, 1.)
        self.assertAlmostEqual(w[0]/w[1], math.exp(.1))
        self.assertNotAlmostEqual(w[0]/w[1], 2.)
        self.assertAlmostEqual(math.fsum(w), 1.)

    def test_identity_order_and_zero_score_positive_mass(self):
        w = coefficients(['b', 'a'], {'a': 1., 'b': 0.}, 1.)
        self.assertAlmostEqual(w[0], 1/(1+math.e))
        self.assertGreater(w[0], 0.)

    def test_equal_and_singleton(self):
        self.assertEqual(coefficients(['a', 'b'], {'a': 0., 'b': 0.}, 1.), [.5, .5])
        self.assertEqual(coefficients(['a'], {'a': 3.57}, 1.), [1.])

    def test_shift_invariance_and_temperature(self):
        a = coefficients(['a', 'b'], {'a': .2, 'b': .8}, 1.)
        b = coefficients(['a', 'b'], {'a': 1.2, 'b': 1.8}, 1.)
        for x, y in zip(a, b): self.assertAlmostEqual(x, y)
        flat = coefficients(['a', 'b'], {'a': .2, 'b': .8}, 2.)
        sharp = coefficients(['a', 'b'], {'a': .2, 'b': .8}, .5)
        self.assertLess(flat[1], a[1]); self.assertGreater(sharp[1], a[1])

    def test_stability_for_small_positive_temperature(self):
        self.assertEqual(coefficients(['a', 'b'], {'a': 0., 'b': 4.}, 1e-100), [0., 1.])

    def test_invalid_inputs(self):
        for t in [0., -1., True, float('nan'), float('inf')]:
            with self.assertRaises(ValueError): coefficients(['a'], {'a': 1.}, t)
        for value in [-.1, 4.1, True, float('nan'), float('inf')]:
            with self.assertRaises(ValueError): coefficients(['a'], {'a': value}, 1.)
        for ids, values in [([], {}), (['a','a'], {'a':1.}), (['a'], {'b':1.}), (['a'], {'a':1.,'b':2.})]:
            with self.assertRaises(ValueError): coefficients(ids, values, 1.)


if __name__ == '__main__': unittest.main()
