"""The new mapping must consume fit scores, freeze membership and keep identity."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_choice_dpp_b095_fit_score_softmax1200 as experiment
from choice_dpp_score_softmax import coefficients
from jev_dpp_fit_score_router import decision_weights,RUBRIC_ID


class FitSoftmaxTests(unittest.TestCase):
    def test_comparison_registration_keeps_both_score_targets(self):
        self.assertEqual(len(experiment.ALL),13)
        self.assertEqual(len(set(experiment.ALL)),13)
        self.assertEqual(len(experiment.PRETTY),13)
        self.assertEqual(experiment.location(experiment.FIT_METHOD),experiment.FIT)
        self.assertEqual(experiment.location(experiment.LEGACY_SOFT_METHOD),experiment.LEGACY_SOFT)
        self.assertNotEqual(experiment.FIT,experiment.OUT)
        config=json.loads((ROOT/'configs/jev_dpp_fit_score_softmax.json').read_text())
        self.assertEqual(config['score_source'],str(experiment.FIT.relative_to(ROOT)))
        self.assertEqual(config['weight_temperature'],1)
        self.assertFalse(config['uniform_blending'])

    def test_cached_fit_grades_keep_members_and_use_raw_score_differences(self):
        source=experiment.FIT
        mix=json.loads((source/'mixtures.json').read_text())
        metadata=json.loads((source/'pool_metadata.json').read_text())
        rid=next(iter(mix));m=mix[rid]
        decision=json.loads((source/'decisions'/(rid+'.json')).read_text())
        self.assertEqual(decision['rubric_id'],RUBRIC_ID)
        indices,linear=decision_weights(decision,metadata)
        self.assertEqual(indices,m['indices']);self.assertEqual(linear,m['weights'])
        ids=m['expert_ids'];scores=m['scores'];w=coefficients(ids,scores,1)
        self.assertEqual(len(w),m['k'])
        self.assertTrue(all(v>0 for v in w))
        self.assertAlmostEqual(math.fsum(w),1)
        self.assertAlmostEqual(w[0]/w[-1],math.exp(scores[ids[0]]-scores[ids[-1]]))
        self.assertNotAlmostEqual(w[0]/w[-1],linear[0]/linear[-1])
        wrong=dict(decision,rubric_id='legacy-responsibility')
        with self.assertRaises(ValueError):decision_weights(wrong,metadata)


if __name__=='__main__':unittest.main()
