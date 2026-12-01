"""Experiment controls: reference RNG, zero coefficients, Score diagnostics and resume paths."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from run_choice_dpp_b095_score1200 import weight_features, location, OUT, EQUAL, EQUAL_METHOD, METHOD, ALL
from jev_dpp_score_router import score_weights
from choice_dpp_reference_rng import cuda_state_bytes, decode_cuda_state


class ScoreExperimentTests(unittest.TestCase):
    def test_nine_methods_and_primary_reference_are_separate(self):
        self.assertEqual(len(ALL), 9)
        self.assertEqual(location(METHOD), OUT)
        self.assertEqual(location(EQUAL_METHOD), EQUAL)
        self.assertNotEqual(OUT, EQUAL)

    def test_entropy_support_and_effective_cardinality(self):
        a = weight_features(dict(weights=[.5, .5, 0.], weight_fallback_reason=None))
        self.assertEqual((a['k'], a['nonzero_weight_k']), (3, 2))
        self.assertAlmostEqual(a['entropy'], math.log(2))
        self.assertAlmostEqual(a['effective_weight_count'], 2.)
        b = weight_features(dict(weights=[1/3]*3, weight_fallback_reason='all_scores_zero_equal'))
        self.assertTrue(b['all_zero_fallback'])
        self.assertEqual(b['distance_to_equal_l1'], 0.)

    def test_original_score_not_probability_controls_coefficients(self):
        w, reason = score_weights(['a', 'b'], {'a': 3.57, 'b': 3.17})
        self.assertAlmostEqual(w['a'], .529673590504451)
        self.assertIsNone(reason)
        self.assertNotEqual(w['a'], .95)

    def test_seed_and_large_reference_offset_roundtrip(self):
        self.assertEqual(decode_cuda_state(cuda_state_bytes(0, 2**40)), (0, 2**40))


if __name__ == '__main__': unittest.main()
