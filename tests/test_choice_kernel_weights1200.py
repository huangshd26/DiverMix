"""Meaningful probability/geometry invariants and experiment-isolation checks."""
import ast
import itertools
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from choice_kernel_weights import compute,VARIANTS
import run_choice_kernel_weights1200 as run
import audit_choice_kernel_weights1200 as auditor
import continue_choice_kernel_weights1200 as controller

class WeightTests(unittest.TestCase):
    def setUp(self):
        self.ids=['a','b','c'];self.p=dict(a=.4,b=.4,c=.2)
        self.K=np.array([[1.,.6,0],[.6,1.,0],[0,0,1.]])
    def call(self,v,K=None,p=None,ix=None):
        return compute(self.p if p is None else p,self.K if K is None else K,self.ids,[0,1,2] if ix is None else ix,v)
    def test_orthogonal_limit_quality_equals_joint(self):
        np.testing.assert_allclose(self.call('quality',K=np.eye(3))['weights'],self.call('joint',K=np.eye(3))['weights'])
    def test_quality_ignores_geometry_in_coefficients(self):
        np.testing.assert_allclose(self.call('quality')['weights'],self.call('quality',K=np.eye(3))['weights'])
    def test_kernel_ignores_choice_in_coefficients(self):
        np.testing.assert_allclose(self.call('kernel')['weights'],self.call('kernel',p=dict(a=.2,b=.3,c=.5))['weights'])
    def test_joint_redundancy_changes_quality_weights(self):
        a=self.call('quality')['weights'];b=self.call('joint')['weights'];self.assertGreater(b[2],a[2])
    def test_global_pmax_not_replaced_with_selected_pmax(self):
        r=self.call('quality',p=dict(a=.6,b=.25,c=.15),ix=[1,2])
        np.testing.assert_allclose(r['quality_squared'],16*(.05+.95*np.array([.25,.15])/.6))
    def test_permutation_invariance(self):
        for v in VARIANTS:
            np.testing.assert_allclose(self.call(v,ix=[2,0,1])['weights'],np.array(self.call(v)['weights'])[[2,0,1]])
    def test_sign_conjugation_invariance_is_not_signed_interference(self):
        signs=np.array([-1.,1.,1.]);other=self.K*signs[:,None]*signs[None,:]
        np.testing.assert_allclose(self.call('joint')['weights'],self.call('joint',K=other)['weights'])
    def test_no_hidden_singular_fallback(self):
        with self.assertRaises(np.linalg.LinAlgError):self.call('joint',K=np.ones((3,3)))
    def test_exact_two_state_probability_under_full_enumeration(self):
        r=self.call('joint');q=np.sqrt(r['quality_squared']);L=q[:,None]*self.K*q[None,:]
        for i in range(3):
            yes=denom=0
            for mask in itertools.product([0,1],repeat=3):
                ix=[j for j,b in enumerate(mask) if b]
                if not (set(range(3))-{i}).issubset(ix):continue
                mass=np.linalg.det(L[np.ix_(ix,ix)]);denom+=mass
                if i in ix:yes+=mass
            self.assertAlmostEqual(yes/denom,r['conditional_inclusion'][i],places=13)
    def test_positive_weights_no_membership_change(self):
        for v in VARIANTS:
            r=self.call(v);self.assertEqual(r['indices'],[0,1,2]);self.assertEqual(r['k'],3)
            self.assertGreater(min(r['weights']),0);self.assertAlmostEqual(sum(r['weights']),1)
    def test_input_errors(self):
        for v,p,ix in [('unknown',self.p,[0]),('joint',dict(a=1.,b=0.,c=0.),[1]),('joint',self.p,[0,0])]:
            with self.assertRaises(ValueError):self.call(v,p=p,ix=ix)

class ExperimentTests(unittest.TestCase):
    def tearDown(self):run.configure('quality')
    def test_three_roots_and_23_historical_controls(self):
        roots=set();methods=set()
        for v in VARIANTS:
            run.configure(v);roots.add(run.OUT);methods.add(run.METHOD)
            self.assertEqual(controller.armroot(v),run.OUT);self.assertEqual(controller.method(v),run.METHOD)
            self.assertEqual(len(set(run.ALL)),24);self.assertEqual(len(run.CORE),12)
            self.assertTrue(all(run.history_location(m).is_dir() for m in run.COMPARATORS))
        self.assertEqual(len(roots),3);self.assertEqual(len(methods),3)
    def test_independent_auditor_has_explicit_path_and_correct_scope(self):
        self.assertIs(auditor.Path,Path)
        for v in VARIANTS:auditor.configure(v);self.assertEqual(auditor.OUT,run.OUT)
    def test_no_score_dependency_in_weight_module(self):
        p=ROOT/'scripts/choice_kernel_weights.py';tree=ast.parse(p.read_text())
        imports=[n.module or '' for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
        self.assertEqual(imports,['parameter_dpp_quality_floor'])
        self.assertNotIn('scores',ast.unparse(tree))
    def test_scope_generation_and_shapes(self):
        cfg=json.loads((ROOT/'configs/choice_kernel_weights1200.json').read_text())
        baseline=json.loads((run.BASE/'protocol.json').read_text())
        self.assertEqual(cfg['generation'],baseline['generation']);self.assertEqual(cfg['new_formal_generations'],3600)
        self.assertEqual(cfg['combined_records'],31200);self.assertFalse(cfg['score_inputs'])
        self.assertFalse(cfg['delete_experts']);self.assertFalse(cfg['expert_norm_division'])
    def test_all_new_scripts_compile(self):
        for n in run.CODE:
            if n.endswith('.py'):compile((ROOT/n).read_text(),n,'exec')

if __name__=='__main__':unittest.main()
