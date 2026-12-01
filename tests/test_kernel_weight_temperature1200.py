"""Temperature limits, exact repeated coefficients, frozen experiment scope."""
import ast
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from kernel_weight_temperature import coefficients,TEMPERATURES
import run_kernel_weight_temperature1200 as run
import audit_kernel_weight_temperature1200 as audit
import continue_kernel_weight_temperature1200 as controller

class WeightTests(unittest.TestCase):
 def setUp(self):
  self.nu=np.array([.4,.7,.95]);p=self.nu/(1+self.nu);self.old=(p/p.sum()).tolist()
 def call(self,t):return coefficients(self.nu,self.old,t)
 def test_T1_preserves_exact_original_floats(self):self.assertEqual(self.call(1.),self.old)
 def test_power_mapping_agrees(self):
  for t in TEMPERATURES:
   p=self.nu/(1+self.nu);w=p**(1/t);w/=w.sum();np.testing.assert_allclose(self.call(t),w,atol=1e-14)
 def test_uniform_fixed_point(self):
  for t in TEMPERATURES:np.testing.assert_allclose(coefficients([.6]*3,[1/3]*3,t),[1/3]*3)
 def test_temperature_reduces_weight_ratio(self):
  ratios=[max(self.call(t))/min(self.call(t)) for t in TEMPERATURES];self.assertGreater(ratios[0],ratios[1]);self.assertGreater(ratios[1],ratios[2])
 def test_rank_is_preserved_and_all_members_positive(self):
  for t in TEMPERATURES:
   w=self.call(t);self.assertGreater(min(w),0);self.assertAlmostEqual(sum(w),1);self.assertEqual(np.argsort(w).tolist(),[0,1,2])
 def test_singleton(self):
  for t in TEMPERATURES:self.assertEqual(coefficients([.8],[1.],t),[1.])
 def test_invalid_temperatures(self):
  for t in [True,0,-1,.5,2,float('nan')]:
   with self.assertRaises(ValueError):self.call(t)
 def test_changed_or_invalid_cached_weights_rejected(self):
  for nu,w in [([],[]),([.4,.8],[.5,.5]),([0],[1.]),([float('nan')],[1.]),([1.2],[1.])]:
   with self.assertRaises(ValueError):coefficients(nu,w,1.)
 def test_source_arrays_unchanged(self):
  a=self.nu.copy();b=list(self.old);self.call(.75);np.testing.assert_array_equal(a,self.nu);self.assertEqual(b,self.old)

class ExperimentTests(unittest.TestCase):
 def tearDown(self):run.configure(1.)
 def test_three_new_arms_and_all_26_controls(self):
  paths=set();methods=set()
  for t in TEMPERATURES:
   run.configure(t);paths.add(run.OUT);methods.add(run.METHOD)
   self.assertEqual(controller.armroot(t),run.OUT);self.assertEqual(controller.method(t),run.METHOD)
   self.assertEqual(len(set(run.ALL)),27);self.assertEqual(len(run.CORE),15)
   self.assertTrue(all(run.history_location(m).is_dir() for m in run.COMPARATORS))
  self.assertEqual(len(paths),3);self.assertEqual(len(methods),3)
 def test_scope_and_generation_config(self):
  c=json.loads((ROOT/'configs/kernel_weight_temperature1200.json').read_text());old=json.loads((run.REFERENCE/'protocol.json').read_text())
  self.assertEqual(c['generation'],old['generation']);self.assertEqual(c['new_formal_generations'],3600)
  self.assertEqual(c['combined_records'],34800);self.assertTrue(c['repeat_T1_with_new_generation']);self.assertFalse(c['score_weight_inputs'])
 def test_single_gpu_process_chain(self):
  self.assertEqual(controller.STAGES,['routing-audit','gpu-chain','analyze','audit'])
  text=(ROOT/'scripts/run_kernel_weight_temperature1200.py').read_text();self.assertIn('for stage in [adapt,preflight,run]',text)
 def test_no_score_dependency_in_weight_module(self):
  tree=ast.parse((ROOT/'scripts/kernel_weight_temperature.py').read_text())
  self.assertFalse(any('score' in (n.module or '').lower() for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)))
 def test_auditor_path_and_arm_configuration(self):
  self.assertIs(audit.Path,Path)
  for t in TEMPERATURES:audit.configure(t);self.assertEqual(audit.OUT,run.OUT)
 def test_full_T1_token_repeat_is_required(self):
  text=(ROOT/'scripts/audit_kernel_weight_temperature1200.py').read_text()
  self.assertIn("assert r[key]==old_kernel[i][key]",text);self.assertIn("'output_tokens'",text);self.assertIn('T1_new_generations_tokens_identical',text)
 def test_all_new_scripts_compile(self):
  for n in run.CODE:
   if n.endswith('.py'):compile((ROOT/n).read_text(),n,'exec')

if __name__=='__main__':unittest.main()
