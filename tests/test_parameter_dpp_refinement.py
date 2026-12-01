"""Objective, neighborhood, pruning, and degenerate-case verification."""
import itertools
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from parameter_dpp import greedy_map
from parameter_dpp_refinement import local_refine_map, exact_map_pruned, neighbors


def objective(L, selected):
    if not selected:return 0.
    sign, value=np.linalg.slogdet(L[np.ix_(selected,selected)])
    return float(value) if sign>0 else -np.inf


class RefinementTests(unittest.TestCase):
    def test_add_delete_and_swap(self):
        fixtures=[(np.diag([4.,2.,.5]),[],[0,1],'add'),
                  (np.diag([4.,.5]),[0,1],[0],'delete'),
                  (np.diag([2.,4.]),[0],[0,1],'add')]
        for L,initial,expected,operation in fixtures:
            result=local_refine_map(L,initial)
            self.assertEqual(result['selected'],expected)
            self.assertEqual(result['trace'][0]['operation'],operation)
        # One-dimensional duplicate directions: only replacing is beneficial.
        L=np.array([[2.,np.sqrt(8.)],[np.sqrt(8.),4.]])
        result=local_refine_map(L,[0])
        self.assertEqual(result['selected'],[1])
        self.assertEqual(result['trace'][0]['operation'],'swap')

    def test_local_optimality_and_monotonicity(self):
        rng=np.random.default_rng(615)
        for _ in range(12):
            phi=rng.normal(size=(8,6));phi/=np.linalg.norm(phi,axis=1)[:,None]
            K=phi@phi.T;p=rng.uniform(.01,1,8);q=np.sqrt(4*p/p.max());L=q[:,None]*K*q[None,:]
            greedy=greedy_map(p,K);result=local_refine_map(L,greedy['selected'])
            self.assertGreaterEqual(result['logdet']+1e-9,greedy['logdet'])
            for move in result['trace']:
                self.assertGreater(move['log_gain'],1e-10)
                self.assertAlmostEqual(objective(L,move['after'])-objective(L,move['before']),move['log_gain'])
            for candidate,*_ in neighbors(result['selected'],8):
                self.assertLessEqual(objective(L,candidate)-result['logdet'],1e-9)
            self.assertEqual(result['selected'],local_refine_map(L,result['selected'])['selected'])

    def test_pruning_matches_unrestricted_exhaustion(self):
        rng=np.random.default_rng(104)
        for _ in range(8):
            phi=rng.normal(size=(7,5));L=phi@phi.T
            scales=np.array([.1,.2,.5,.7,1,2,4]);L=scales[:,None]*L*scales[None,:]
            exact=exact_map_pruned(L)
            all_values=[objective(L,list(s)) for k in range(8) for s in itertools.combinations(range(7),k)]
            self.assertAlmostEqual(exact['logdet'],max(all_values),places=9)
            self.assertEqual(exact['subsets_evaluated'],2**len(exact['eligible']))

    def test_empty_duplicate_dependent_and_near_singular(self):
        self.assertEqual(local_refine_map(np.empty((0,0)),[])['k'],0)
        self.assertEqual(exact_map_pruned(np.empty((0,0)))['logdet'],0)
        self.assertEqual(local_refine_map([[4.,4.],[4.,4.]],[0])['selected'],[0])
        self.assertEqual(local_refine_map([[4.,4.-1e-12],[4.-1e-12,4.]],[0])['k'],1)
        self.assertEqual(local_refine_map([[1.]],[])['selected'],[])
        self.assertEqual(local_refine_map([[1.+1e-12]],[],tol=1e-10)['selected'],[])

    def test_validation_and_budget(self):
        for L,S in [([[1.,2.],[2.,1.]],[]),([[np.nan]],[]),([[1.,.1],[.2,1.]],[]),
                    ([[1.]],[-1]),([[1.]],[0,0]),([[1.]],[True]),([[0.]],[0])]:
            with self.assertRaises(ValueError):local_refine_map(L,S)
        with self.assertRaises(ValueError):local_refine_map([[1.]],[],tol=0)
        with self.assertRaises(ValueError):exact_map_pruned(np.eye(4)*2,max_eligible=3)


if __name__=='__main__':unittest.main()
