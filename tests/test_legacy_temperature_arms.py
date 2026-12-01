"""Fixed-temperature arm identity, data source and cache alignment guards."""
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_choice_dpp_legacy_temperature1200 as run
from choice_dpp_score_softmax import coefficients


class TemperatureArmsTests(unittest.TestCase):
    def test_arm_ids_outputs_and_reference_methods(self):
        config=json.loads((ROOT/'configs/jev_dpp_legacy_temperature_ablation.json').read_text())
        paths=[];methods=[]
        for arm,t in [('t15',1.5),('t20',2.)]:
            self.assertEqual(run.configure(arm),t)
            self.assertEqual(config['arms'][arm]['weight_temperature'],t)
            self.assertEqual(len(run.ALL),14);self.assertEqual(len(set(run.ALL)),14)
            self.assertEqual(len(run.PRETTY),14)
            self.assertEqual(run.location(run.LEGACY_T1_METHOD),run.LEGACY_T1)
            self.assertEqual(run.location(run.FIT_SOFT_METHOD),run.FIT_SOFT)
            paths.append(run.OUT);methods.append(run.METHOD)
        self.assertNotEqual(paths[0],paths[1]);self.assertNotEqual(methods[0],methods[1])
        self.assertEqual(config['score_source'],str(run.SCORE.relative_to(ROOT)))
        with self.assertRaises(ValueError):run.configure('t3')

    def test_real_cached_legacy_scores_flatten_without_membership_change(self):
        old=json.loads((run.SCORE/'mixtures.json').read_text())
        reference=json.loads((run.LEGACY_T1/'mixtures.json').read_text())
        rid=next(iter(old));a=old[rid];b=reference[rid]
        self.assertEqual(a['indices'],b['indices']);self.assertEqual(a['scores'],b['scores'])
        ids=a['expert_ids'];scores=a['scores']
        w1=coefficients(ids,scores,1.)
        self.assertEqual(w1,b['weights'])
        w15=coefficients(ids,scores,1.5);w2=coefficients(ids,scores,2.)
        self.assertLess(max(w15),max(w1));self.assertLess(max(w2),max(w15))
        expected=sorted(range(len(ids)),key=lambda j:-scores[ids[j]])
        for w in [w1,w15,w2]:
            self.assertEqual(sorted(range(len(ids)),key=lambda j:-w[j]),expected)
            self.assertTrue(all(v>0 for v in w))


if __name__=='__main__':unittest.main()
