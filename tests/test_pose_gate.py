import unittest
import numpy as np
from visual_debias.pose_gate import mutual_stats,pose_switches

class PoseGateTests(unittest.TestCase):
    def test_native_and_reversed(self):
        x=np.eye(4);c=np.array([[0,0],[1,0],[0,1],[1,1]],float)
        d=mutual_stats(x,x,c);self.assertEqual(d["distance"],0.);self.assertEqual(d["count"],4)
        self.assertAlmostEqual(d["horizontal_corr"],1.)
        a=mutual_stats(x,x[[1,0,3,2]],c);self.assertAlmostEqual(a["horizontal_corr"],-1.)
        self.assertFalse(pose_switches(d,d,d)["horizontal"])
        g=pose_switches({"distance":.5,"horizontal_corr":-.3},{"distance":.4},{"distance":.45})
        self.assertTrue(g["horizontal_specific"]);self.assertTrue(g["negative_corr"])
    def test_invalid(self):
        with self.assertRaises(ValueError):mutual_stats(np.ones((3,3)),np.eye(3),np.zeros((3,2)))
