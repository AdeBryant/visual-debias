import unittest
import numpy as np
from visual_debias.geometry import transform_points,resize_map,grid_oracle,summarize_geometry

class GeometryTests(unittest.TestCase):
    def test_resize_conjugation(self):
        p=np.array([[0.,0.],[13.,21.],[47.,31.]])
        H=np.array([[1.1,.2,8.],[-.1,.9,2.],[.001,-.002,1.]])
        a=resize_map((48,32),(768,768),(4,-5));b=resize_map((60,70),(768,768),(-3,7))
        np.testing.assert_allclose(transform_points(transform_points(p,H),b),transform_points(transform_points(p,a),b@H@np.linalg.inv(a)),atol=1e-9)
        np.testing.assert_allclose(transform_points(np.array([[0.,0.]]),resize_map((2,4),(4,8))),[[.5,.5]])
    def test_oracle_conditional(self):
        centers=np.array([[7.5,7.5],[23.5,7.5],[7.5,23.5],[23.5,23.5]])
        truth=np.array([[7.5,7.5],[15.5,15.5],[23.5,7.5]])
        err,oracle=grid_oracle(truth,centers,np.array([0,3,0]))
        out=summarize_geometry(err,oracle)
        self.assertAlmostEqual(oracle[1],8*np.sqrt(2.))
        self.assertAlmostEqual(out["3"]["reachable_fraction"],2/3)
        self.assertAlmostEqual(out["3"]["hit"],1/3)
        self.assertAlmostEqual(out["3"]["conditional_hit"],1/2)
        self.assertEqual(summarize_geometry(np.array([12.]),np.array([11.]))["3"]["conditional_hit"],None)
    def test_invalid(self):
        with self.assertRaises(ValueError):grid_oracle([[0,0]],[[1,1]],[-1])
        with self.assertRaises(ValueError):summarize_geometry([0],[1])

if __name__=="__main__":unittest.main()
