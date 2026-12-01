"""Fixed beta selection, equal fusion and reconstruction of reference RNG offsets."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from choice_dpp_b095_equal_routing import select
from parameter_dpp_quality_floor import select as floor_select
from choice_dpp_reference_rng import build_reference_plan, cuda_state_bytes, decode_cuda_state
from run_choice_dpp_b095_equal1200 import assert_floor_replay


class Beta095EqualTests(unittest.TestCase):
    def test_floor_selection_but_equal_actual_weights(self):
        p = {'a': .9, 'b': .08, 'c': .02, 'zero': 0.}
        a = select(p, np.eye(4), list(p)); b = floor_select(p, np.eye(4), list(p), beta=.95)
        self.assertEqual(a['indices'], [0, 1, 2])
        self.assertEqual(a['weights'], [1/3]*3)
        self.assertEqual(a['conditional_choice_weights'], b['weights'])
        self.assertEqual(a['refined'], b['refined'])
        self.assertEqual(a['beta'], .95)

    def test_stable_registry_alignment(self):
        r = select({'a': .8, 'b': .2, 'zero': 0.}, np.eye(3), ['zero', 'b', 'a'])
        self.assertEqual(r['indices'], [1, 2]); self.assertEqual(r['weights'], [.5, .5])

    def test_replay_checks_structure_and_float_tolerance_separately(self):
        expected = dict(selected=[0, 2], logdet=3., trace=[dict(operation='swap', index=1)])
        actual = dict(selected=[0, 2], logdet=3.+1e-13, trace=[dict(operation='swap', index=1)])
        self.assertLess(assert_floor_replay(actual, expected), 1e-12)
        actual['selected'] = [0, 1]
        with self.assertRaises(AssertionError): assert_floor_replay(actual, expected)

    def test_seed_offset_roundtrip(self):
        for offset in [0, 12, 2**42]:
            self.assertEqual(decode_cuda_state(cuda_state_bytes(0, offset)), (0, offset))
        for offset in [-4, 3, 1.5, True, 2**64]:
            with self.assertRaises(ValueError): cuda_state_bytes(0, offset)

    def test_reference_plan_spans_tasks_without_restarting_counter(self):
        mapping = {'t1': ['r0', 'r1'], 't2': ['r2']}
        records = {'t1': [dict(index=0, generated_tokens=3, output_tokens=[1, 2, 3]),
                          dict(index=1, generated_tokens=2, output_tokens=[1, 2])],
                   't2': [dict(index=0, generated_tokens=1, output_tokens=[1])]}
        p, b = build_reference_plan(['t1', 't2'], mapping, records)
        self.assertEqual([p[r]['start_offset'] for r in ['r0', 'r1', 'r2']], [0, 12, 20])
        self.assertEqual(b, {'t1': 20, 't2': 24})
        records['t2'][0]['generated_tokens'] = 2
        with self.assertRaises(ValueError): build_reference_plan(['t1', 't2'], mapping, records)


if __name__ == '__main__': unittest.main()
