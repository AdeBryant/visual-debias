import unittest
import numpy as np
from visual_debias.reliability import separated_margin,percentile_rank,selective_risk,routing_curve

class ReliabilityTests(unittest.TestCase):
    def test_peak_margin_and_fixed_anchor(self):
        scores=np.array([[.9,.89,.1,.6],[.8,.79,.9,.7]])
        centers=np.array([[0,0],[1,0],[4,0],[5,0]])
        np.testing.assert_allclose(separated_margin(scores,centers,np.array([0,0]),2.),[.3,-.1])
    def test_tie_rank(self):
        np.testing.assert_allclose(percentile_rank([3,2,2,1]),[1,.5,.5,0])
    def test_abstain_route_not_equivalent(self):
        c=selective_risk([3,2,1,0],[1,0,1,0],["a","a","b","b"],(.5,1.))
        self.assertEqual(c["coverage"]["0.5"]["correct"],1)
        r=routing_curve([3,2,1,0],[1,0,1,0],[0,1,1,0],[1,1,0,0],(.25,.5,1.))
        self.assertEqual(r["0.25"]["net"],-1);self.assertEqual(r["0.5"]["net"],0)
        self.assertEqual(r["1.0"]["accuracy"],.5)
    def test_invalid(self):
        with self.assertRaises(ValueError):routing_curve([1],[1],[0],[0])
