"""Integration checks for the new full-cohort wrapper around the frozen algorithm."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import run_jev_frozen_full20_v3 as run
import continue_jev_frozen_full20_v3 as controller

class FullV3Tests(unittest.TestCase):
 def test_scope_and_generation_match_final_profile_and_data(self):
  c=run.read(ROOT/'configs/jev_frozen_full20_v3_experiment.json')
  p=run.read(ROOT/'configs/jev_choice_dpp_kernel_tw075_v1.json');d=run.read(run.DATA/'full20/protocol.json')
  self.assertEqual(c['requests'],d['total_per_method']);self.assertEqual(c['generation'],p['reproduction']['generation'])
  self.assertEqual(c['generation'],d['generation']);self.assertEqual(c['total_records_compared'],5*c['requests'])
  self.assertEqual(c['weight_temperature'],.75);self.assertFalse(c['hyperparameter_tuning'])
 def test_real_frozen_requests_reproduce_members_and_exact_weights(self):
  r=ROOT/'reports/kernel_weight_t075_1200_crn';mix=run.read(r/'mixtures.json');choices=run.read(r/'choices.json')
  ids=[x['expert_id'] for x in run.read(ROOT/'reports/parameter_dpp_v1/adapter_registry.json')]
  K=np.load(ROOT/'reports/parameter_dpp_v1/parameter_kernel.npy')
  selected=sorted(mix,key=lambda rid:mix[rid]['k']);sample=selected[:4]+selected[-4:]+selected[500:504]
  for rid in sample:
   probabilities=choices[rid]['probabilities'] if 'probabilities' in choices[rid] else choices[rid]
   actual=run.choose_and_weight(probabilities,K,ids)
   self.assertEqual(actual['indices'],mix[rid]['indices']);self.assertEqual(actual['weights'],mix[rid]['weights'])
 def test_unequal_subset_sizes_use_equal_subset_then_family_means(self):
  p={'datasets':['a.x','a.y','bbh.z'],'families':{'a.x':'a','a.y':'a','bbh.z':'bbh.z'}}
  a={'a.x':[1]*100,'a.y':[0],'bbh.z':[0]};v=run.aggregate(a,p)
  self.assertEqual(v['families']['a'],.5);self.assertEqual(v['macro'],.25)
 def test_paired_bootstrap_identity(self):
  p={'datasets':['a.x','bbh.z'],'families':{'a.x':'a','bbh.z':'bbh.z'}};a={'a.x':[1,0,1],'bbh.z':[0]}
  c=run.paired_delta(a,a,p);self.assertEqual(c['ci95'],[0,0]);self.assertEqual(c['ties'],4)
 def test_jsonl_does_not_split_literal_unicode_separators(self):
  with tempfile.TemporaryDirectory() as d:
   f=Path(d)/'x.jsonl';f.write_text(json.dumps({'request':'a\u2028b'},ensure_ascii=False)+'\n')
   self.assertEqual(run.rows(f),[{'request':'a\u2028b'}])
 def test_direct_input_alignment_and_cache_counts(self):
  p=run.read(run.OUT/'preparation.json');self.assertTrue(p['passed']);self.assertEqual(p['existing_choice_request_exposures'],1203)
  self.assertEqual(p['new_unique_choice_calls']+p['existing_choice_unique'],p['unique_request_texts'])
  mapping=run.read(run.OUT/'mapping.json');self.assertEqual(sum(map(len,mapping.values())),55046)
 def test_controller_waits_for_choice_and_never_calls_api(self):
  self.assertEqual(len(controller.STAGES),7);self.assertEqual(controller.GPU_STAGES,['adapt','gpu_chain'])
  text=(ROOT/'scripts/continue_jev_frozen_full20_v3.py').read_text()
  self.assertIn('waiting_for_choice',text);self.assertNotIn('run_api(',text)
 def test_all_new_python_compiles(self):
  for f in run.CODE:
   if f.endswith('.py'):compile((ROOT/f).read_text(),f,'exec')

if __name__=='__main__':unittest.main()
