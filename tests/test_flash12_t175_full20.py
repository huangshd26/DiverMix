"""Meaningful full-vs-subset, cache isolation and calibration integration invariants."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import flash12_t175_full20 as x
from flash12_temperature_experiment_v3 import calibrate, ranking


class Full20(unittest.TestCase):
    def test_exact_figure_scope_and_generation_contract(self):
        p = x.read(x.JEV/'protocol.json')
        self.assertEqual(sum(p['samples'].values()), 55046)
        self.assertEqual(len(p['datasets']), 24)
        self.assertEqual(len(set(p['families'].values())), 20)
        self.assertEqual(p['generation'], dict(input_max_tokens=2048, max_new_tokens=256, do_sample=True,
            temperature=.6, top_p=.9, top_k=50, eos_token_id=128001))

    def test_full_rng_is_required_instead_of_subset_generation_reuse(self):
        full = x.read(x.JEV/'reference_rng.json')['requests']
        old = x.read(x.TEMP/'shared/reference_rng.json')['requests']
        # IDs differ between full and subset, so align by literal request text.
        requests = x.rows(x.JEV/'requests.jsonl')
        refs = {x.text_key(r['request']):full[r['request_id']]['start_offset'] for r in requests}
        subset = x.read(x.TEMP/'shared/requests.json')
        self.assertTrue(any(refs[x.text_key(r['request'])] != old[r['request_id']]['start_offset'] for r in subset))

    def test_temperature_keeps_ranks_and_native_identity(self):
        p = dict(a=.6, b=.3, c=.1)
        self.assertEqual(calibrate(p,x.T0), p)
        got = calibrate(p,1.75)
        self.assertEqual(ranking(got), ranking(p))
        self.assertLess(got['a'], p['a'])
        self.assertAlmostEqual(sum(got.values()),1.)

    def test_new_cache_identity_rejects_tampering(self):
        p = {f'expert_{i:03}':1/193 for i in range(193)}
        c = dict(choice_key='key', question_ordered_sha256='question', native_temperature=x.T0,
                 revision='9ff7cf9838e59df461c276b7699d56b244d2af58', native_probabilities=p)
        c['record_sha256']=x.digest(c)
        self.assertEqual(x.validate_choice(c,'key','question'),p)
        c['native_temperature']=1.75
        with self.assertRaises(AssertionError):x.validate_choice(c,'key','question')

    def test_gpu0_only_and_independent_output(self):
        import continue_flash12_t175_full20 as controller
        import inspect
        source=inspect.getsource(controller)
        self.assertIn("'device=0'",source)
        self.assertNotEqual(x.OUT,x.JEV)
        self.assertNotEqual(x.OUT,x.TEMP)
        self.assertEqual(len(x.ALL),6)


if __name__=='__main__':
    unittest.main()
