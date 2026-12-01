"""Identity alignment, frozen factors, equal composition, and invalid inputs."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from choice_dpp_r16_routing import select


class R16RoutingTests(unittest.TestCase):
    def test_rho16_is_not_k16_and_weights_are_equal(self):
        r=select({'e0':.8,'e1':.1,'e2':.1},np.eye(3),['e0','e1','e2'])
        self.assertEqual(r['indices'],[0,1,2]);self.assertEqual(r['weights'],[1/3]*3)
        self.assertEqual((r['rho'],r['eta']),(16.,1.))

    def test_registry_order_and_zero_support(self):
        r=select({'e0':.8,'e1':.2,'e2':0},np.eye(3),['e2','e0','e1'])
        self.assertEqual(r['indices'],[1,2]);self.assertEqual(r['expert_ids'],['e0','e1'])
        self.assertEqual(r['weights'],[.5,.5])

    def test_duplicate_directions_select_one(self):
        r=select({'a':.6,'b':.4},np.ones((2,2)),['a','b'])
        self.assertEqual(r['indices'],[0]);self.assertEqual(r['weights'],[1.])

    def test_fail_closed_on_misalignment_or_corruption(self):
        for p,K,ids in [({'a':1.},np.eye(2),['a']),({'a':.9},[[1]],['a']),
                        ({'a':1.},[[1]],['b']),({'a':float('nan')},[[1]],['a']),
                        ({'a':1.1,'b':-.1},np.eye(2),['a','b'])]:
            with self.assertRaises(ValueError):select(p,K,ids)


if __name__=='__main__':unittest.main()
