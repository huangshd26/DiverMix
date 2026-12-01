"""Cached v3 scores, identical membership and a single T1 -> T2 change."""
import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_jev_request_fit_v3_t2_1200 as run
from choice_dpp_score_softmax import coefficients
from jev_dpp_request_fit_router import decision_weights


class TemperatureTests(unittest.TestCase):
    def test_distinct_output_and_complete_historical_controls(self):
        self.assertEqual(len(set(run.ALL)),17)
        self.assertEqual(set(run.LABELS),set(run.ALL))
        self.assertEqual(run.location(run.OLD_METHOD),run.SOURCE)
        self.assertEqual(run.location(run.METHOD),run.OUT)
        self.assertNotEqual(run.SOURCE,run.OUT)
        self.assertEqual(run.TEMPERATURE,2.)

    def test_real_cached_scores_keep_assets_and_apply_raw_temperature(self):
        mixtures=run.read(run.SOURCE/'mixtures.json');meta=run.read(run.SOURCE/'pool_metadata.json')
        rid=next(iter(mixtures));m=mixtures[rid];d=run.read(run.SOURCE/'decisions'/(rid+'.json'))
        original=copy.deepcopy(d);indices,w1=decision_weights(d,meta)
        w2=coefficients(m['expert_ids'],m['scores'],2.)
        shifted=copy.deepcopy(d);shifted.update(temperature=2.,weights=dict(zip(m['expert_ids'],w2)))
        self.assertEqual(decision_weights(shifted,meta),(indices,w2))
        self.assertEqual(d,original)
        self.assertAlmostEqual(w2[0]/w2[-1],math.exp((m['scores'][m['expert_ids'][0]]-m['scores'][m['expert_ids'][-1]])/2))
        self.assertLessEqual(max(w2),max(w1))

    def test_all_1200_cached_mappings_flatten_without_removing_members(self):
        mixtures=run.read(run.SOURCE/'mixtures.json')
        self.assertEqual(len(mixtures),1200)
        for m in mixtures.values():
            w1=m['weights'];w2=coefficients(m['expert_ids'],m['scores'],2.)
            self.assertEqual(len(w2),m['k'])
            self.assertTrue(all(w>0 for w in w2))
            self.assertAlmostEqual(math.fsum(w2),1.)
            self.assertLessEqual(max(w2),max(w1)+1e-12)
            self.assertGreaterEqual(1/math.fsum(w*w for w in w2),1/math.fsum(w*w for w in w1)-1e-10)


if __name__=='__main__':unittest.main()
