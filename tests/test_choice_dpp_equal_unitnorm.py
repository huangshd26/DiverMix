"""Check actual update amplitudes, identity alignment and absence of rescaling."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from choice_dpp_equal_unitnorm import coefficients


class UnitNormTests(unittest.TestCase):
    def test_no_second_normalization(self):
        self.assertEqual(coefficients(['a', 'b'], {'a': 10., 'b': 2.}), [.05, .25])
        self.assertAlmostEqual(sum(coefficients(['a', 'b'], {'a': 10., 'b': 2.})), .3)

    def test_single_expert_is_also_divided(self):
        self.assertEqual(coefficients(['a'], {'a': 4.}), [.25])

    def test_identity_alignment_not_registry_position(self):
        self.assertEqual(coefficients(['b', 'a'], {'a': 10., 'b': 2.}), [.25, .05])

    def test_sum_ba_equals_equal_unit_directions(self):
        A = [np.array([[1., 2.]]), np.array([[2., -1.]])]
        B = [np.array([[3.], [4.]]), np.array([[1.], [-2.]])]
        updates = [b@a for a, b in zip(A, B)]
        norms = {str(i): float(np.linalg.norm(v)) for i, v in enumerate(updates)}
        w = coefficients(['0', '1'], norms)
        packed = np.concatenate([w[i]*B[i] for i in range(2)], axis=1)@np.concatenate(A, axis=0)
        np.testing.assert_allclose(packed, sum(updates[i]/norms[str(i)] for i in range(2))/2)

    def test_invalid_and_duplicate_inputs(self):
        for value in [0., -1., float('nan'), float('inf'), True]:
            with self.assertRaises(ValueError): coefficients(['a'], {'a': value})
        for ids in [[], ['a', 'a']]:
            with self.assertRaises(ValueError): coefficients(ids, {'a': 1.})
        with self.assertRaises(KeyError): coefficients(['unknown'], {'a': 1.})


if __name__ == '__main__': unittest.main()
