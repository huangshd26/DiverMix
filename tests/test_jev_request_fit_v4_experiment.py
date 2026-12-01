"""Verify experiment isolation, fixed ablation, cache identity and smoke scope."""
import collections
import copy
import json
import math
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_jev_request_fit_v4_temperatures1200 as run
import run_jev_request_fit_v4_score1200 as scoring
from choice_dpp_score_softmax import coefficients
from jev_dpp_request_fit_v4 import prepare_score_inputs,QUESTION
from jev_semantic_router import validate_response


class ExperimentTests(unittest.TestCase):
    def tearDown(self):run.configure(1.)

    def test_three_distinct_outputs_and_all_seventeen_controls(self):
        outputs=set();methods=set()
        for t in [1.,1.5,2.]:
            run.configure(t);outputs.add(run.OUT);methods.add(run.METHOD)
            self.assertEqual(len(run.ALL),18)
            self.assertEqual(set(run.ALL),set(run.COMPARATORS)|{run.METHOD})
            self.assertEqual(run.location(run.METHOD),run.OUT)
            self.assertNotEqual(run.SOURCE,run.OUT)
        self.assertEqual(len(outputs),3);self.assertEqual(len(methods),3)
        for bad in [True,0.,3.,float('nan')]:
            with self.assertRaises(ValueError):run.configure(bad)

    def test_temperature_changes_only_mapping_and_preserves_zero_scored_member(self):
        ids=['a','b','c'];scores={'a':0.,'b':.7,'c':2.8};previous=copy.deepcopy(scores)
        maximum=[]
        for t in run.TEMPERATURES:
            w=coefficients(ids,scores,t);maximum.append(max(w))
            self.assertEqual(len(w),3);self.assertTrue(all(x>0 for x in w));self.assertAlmostEqual(sum(w),1.)
            self.assertAlmostEqual(w[2]/w[0],math.exp(2.8/t))
        self.assertEqual(scores,previous);self.assertEqual(maximum,sorted(maximum,reverse=True))

    def test_production_and_control_namespaces_never_collide(self):
        from unittest.mock import patch
        with patch.object(scoring,'sha',return_value='protocol'):
            a=scoring.namespace({},'request',{'sdk':'fixture'})
            b=scoring.namespace({},'request',{'sdk':'fixture'},True)
        self.assertNotEqual(a,b)

    def test_all_four_ceilings_have_two_preflight_controls(self):
        source=run.prior.SOURCE;requests=json.loads((source/'requests.json').read_text())
        requests_by_id={r['request_id']:r['request'] for r in requests}
        selections=json.loads((source/'selections.json').read_text());mapping=json.loads((source/'mapping.json').read_text())
        cards=json.loads((source/'cards.json').read_text())
        ids=list(dict.fromkeys([max(selections,key=lambda r:selections[r]['k']),max(requests,key=lambda r:len(r['request']))['request_id']]+
            [mapping[t][i] for t,i in [('bbh.navigate',15),('qasc.default',7),('dbpedia_14.dbpedia_14',16),
                                      ('amazon_polarity.amazon_polarity',20),('bbh.web_of_lies',0),('adversarial_qa.droberta',18)]]))
        self.assertEqual(len(ids),8);counts=collections.Counter()
        for rid in ids:
            _,matches,calls=prepare_score_inputs(requests_by_id[rid],selections[rid]['expert_ids'],cards)
            for eid,payload in calls.items():
                cap=matches[eid]['maximum_score'];counts[cap]+=1
                self.assertEqual(len(payload['questions'][QUESTION]['criteria']),cap+1)
                self.assertNotIn('completion',payload['state'])
        self.assertEqual(set(counts),{1,2,3,4});self.assertGreaterEqual(min(counts.values()),2)

    def test_real_backend_response_validator_rejects_score_beyond_dynamic_rubric(self):
        questions={'q':dict(type='score',criteria=['none','broad'],instructions='fixture')}
        raw=dict(model='fixture-model',usage=dict(input_tokens=1,output_tokens=1),
                 answers={'q':dict(type='score',score=.9,confidence=.5,probabilities={'0':.1,'1':.9})})
        validate_response(raw,questions,'fixture-model')
        raw['answers']['q']['score']=1.1
        with self.assertRaises(ValueError):validate_response(raw,questions,'fixture-model')

    def test_scope_does_not_add_utility_probes_or_extra_seeds(self):
        cfg=json.loads(scoring.CONFIG.read_text())
        self.assertEqual(cfg['temperatures'],[1.,1.5,2.])
        self.assertEqual(cfg['formal_requests_per_temperature']*len(cfg['temperatures']),3600)
        self.assertEqual(cfg['unique_selected_targets'],16891)
        self.assertFalse(cfg['expert_norm_division']);self.assertFalse(cfg['delete_experts'])
        self.assertFalse(cfg['uniform_blending'])
        self.assertEqual(cfg['generation']['temperature'],.6)


if __name__=='__main__':unittest.main()
