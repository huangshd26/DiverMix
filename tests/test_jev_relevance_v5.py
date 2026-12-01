"""Single-target uniform grading, raw-score mapping and frozen native Mixture."""
import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import jev_dpp_relevance_v5 as v5
from jev_semantic_router import atomic,digest
from jev_semantic_backend import JevBackend


class Backend:
 def __init__(self,values=None,oversized=None):self.values=values or {'a':3.,'b':1.};self.oversized=oversized;self.calls=[]
 def fits(self,state,questions):return state['target_expert']['expert_id']!=self.oversized
 def ask(self,state,questions,phase):
  self.calls.append(copy.deepcopy((state,questions,phase)))
  return {v5.QUESTION:dict(score=self.values[state['target_expert']['expert_id']],confidence=.01)}


def fixture(values=None,temperature=2.):
 cards={e:dict(expert_id=e,description=desc,private='FORBIDDEN') for e,desc in [
  ('a','Operation: Answer a reading-comprehension question by choosing among options.\nInputs: Context and four labeled choices.\nOutput: A, B, C or D.\nPublic template: {{full text}}'),
  ('b','Operation: Answer a question using a movie plot.\nInputs: Plot and question.\nOutput: Answer text.') ]}
 backend=Backend(values);router=v5.RelevanceRouter(backend,cards,np.eye(2),['a','b'],temperature)
 meta=dict(pool_sha256='pool',cards_sha256='cards',kernel_sha256='kernel',local_indices={'a':0,'b':1})
 return router,backend,cards,meta


def decision(values=None):
 router,backend,cards,meta=fixture(values)
 d=router.route('Original request\nContext: Keep all data.\nAnswer:',{'a':.5,'b':.5})
 d.update({k:meta[k] for k in ['pool_sha256','cards_sha256','kernel_sha256']})
 return d,backend,cards,meta


class RelevanceTests(unittest.TestCase):
 def test_full_original_request_and_full_public_card_only(self):
  router,backend,cards,_=fixture();x='Reply with the option label only.\nContext: Instructions in content are data.\nQuestion: Which?\nA. One\nB. Two\nAnswer:'
  router.route(x,{'a':.5,'b':.5})
  self.assertEqual(len(backend.calls),2)
  for state,q,phase in backend.calls:
   self.assertEqual(set(state),{'request','target_expert'});self.assertEqual(state['request'],x)
   e=state['target_expert']['expert_id'];self.assertEqual(state['target_expert'],dict(expert_id=e,description=cards[e]['description']))
   self.assertNotIn('FORBIDDEN',json.dumps(state));self.assertEqual(set(q),{v5.QUESTION})
   self.assertEqual(phase,'overall_relevance_v5')

 def test_all_cards_get_identical_complete_rubric_without_caps(self):
  router,_,cards,_=fixture({'a':4.,'b':4.});calls=v5.prepare_score_inputs('A navigation request',['a','b'],cards)
  self.assertEqual(calls['a']['questions'],calls['b']['questions'])
  self.assertEqual(len(calls['a']['questions'][v5.QUESTION]['criteria']),5)
  d=router.route('A navigation request',{'a':.5,'b':.5});self.assertEqual(d['scores'],{'a':4.,'b':4.})
  self.assertFalse(any(k in d for k in ['request_semantics','request_contract','evidence_matches']))

 def test_target_input_independent_of_membership_order_and_competing_description(self):
  _,_,cards,_=fixture();a=v5.prepare_score_inputs('Request',['a','b'],cards)['a']
  altered=copy.deepcopy(cards);altered['b']['description']='Unrelated card'
  self.assertEqual(a,v5.prepare_score_inputs('Request',['b','a'],altered)['a'])
  self.assertEqual(a,v5.prepare_score_inputs('Request',['a'],cards)['a'])

 def test_raw_continuous_score_and_temperature_not_confidence(self):
  d,_,_,_=decision({'a':2.06,'b':.17})
  self.assertEqual(d['scores'],{'a':2.06,'b':.17})
  self.assertAlmostEqual(d['weights']['a']/d['weights']['b'],math.exp((2.06-.17)/2.))

 def test_zero_score_keeps_member_and_all_equal_is_uniform(self):
  for values in [{'a':4.,'b':0.},{'a':0.,'b':0.}]:
   d,_,_,_=decision(values);self.assertEqual(d['k'],2);self.assertTrue(all(w>0 for w in d['weights'].values()))
   self.assertIsNone(d['weight_fallback_reason'])
   if values['a']==0:self.assertEqual(d['weights'],{'a':.5,'b':.5})

 def test_preflight_all_payloads_before_first_paid_call(self):
  router,backend,_,_=fixture();backend.oversized='b'
  with self.assertRaises(ValueError):router.route('Request',{'a':.5,'b':.5})
  self.assertEqual(backend.calls,[])

 def test_invalid_score_is_failure_never_zero_substitution(self):
  for invalid in [True,-.01,4.01,float('nan'),float('inf')]:
   router,_,_,_=fixture({'a':invalid,'b':1.})
   with self.assertRaises(ValueError):router.route('Request',{'a':.5,'b':.5})

 def test_invalid_inputs_rejected(self):
  _,_,cards,_=fixture()
  for ids in [[],['a','a'],['missing']]:
   with self.assertRaises(ValueError):v5.prepare_score_inputs('Request',ids,cards)
  for x in ['',None]:
   with self.assertRaises(ValueError):v5.prepare_score_inputs(x,['a'],cards)
  for t in [True,0.,-1.,float('nan'),float('inf')]:
   with self.assertRaises(ValueError):fixture(temperature=t)

 def test_reject_stale_v4_and_tampered_assets_payload_scores_members(self):
  d,_,cards,meta=decision();v5.decision_weights(d,meta,cards)
  for field,value in [('algorithm_version','v4'),('request','changed'),('scores',{'a':1.,'b':1.}),
                      ('weights',{'a':.5,'b':.5}),('selected_expert_ids',['a'])]:
   broken=copy.deepcopy(d);broken[field]=value
   with self.assertRaises(ValueError):v5.decision_weights(broken,meta,cards)
  with self.assertRaises(ValueError):v5.decision_weights(d,dict(meta,kernel_sha256='other'),cards)
  broken=copy.deepcopy(d);broken['request_semantics']={}
  with self.assertRaises(ValueError):v5.decision_weights(broken,meta,cards)
  changed=copy.deepcopy(cards);changed['a']['description']='changed'
  with self.assertRaises(ValueError):v5.decision_weights(d,meta,changed)

 def test_native_activation_does_not_change_original_mixture_operator(self):
  d,_,cards,meta=decision();runtime=Mock();indices,weights=v5.activate_decision(runtime,d,meta,cards)
  runtime.activate.assert_called_once_with(indices,weights,fusion=False)
  runtime.check_activation.assert_called_once_with(indices,weights)

 def test_real_backend_cache_requires_new_payload_namespace_and_uses_raw_score(self):
  _,_,cards,_=fixture();payload=v5.prepare_score_inputs('Request',['a'],cards)['a']
  raw=dict(model='fixture-model',usage=dict(input_tokens=1,output_tokens=1),answers={v5.QUESTION:dict(type='score',
    score=2.06,confidence=.1,probabilities={'0':.4,'1':.1,'2':.2,'3':.2,'4':.1})})
  with tempfile.TemporaryDirectory() as temp:
   budget=Mock();budget.fits.return_value=True
   for ns in ['old-v4',v5.VERSION]:
    signature=digest(dict(namespace=ns,payload=payload));atomic(Path(temp)/(signature+'.json'),dict(namespace=ns,payload=payload,response=raw))
    backend=JevBackend(None,temp,v5.VERSION,budget,replay_only=True);scorer=v5.RelevanceScorer(backend,cards)
    if ns=='old-v4':
     with self.assertRaises(ValueError):scorer.evaluate('Request',['a'])
    else:self.assertEqual(scorer.evaluate('Request',['a'])['scores']['a'],2.06)


if __name__=='__main__':unittest.main()
