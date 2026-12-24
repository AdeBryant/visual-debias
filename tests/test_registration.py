import unittest
import numpy as np
from visual_debias.registration import source_interior,overlap_grid,reference_transfer,reference_inliers,spread

class RegistrationTests(unittest.TestCase):
    def test_source_only_and_overlap(self):
        self.assertEqual(len(source_interior()),38*38)
        h=np.array([[1,0,100],[0,1,0],[0,0,1.]])
        p,q=overlap_grid(h)
        np.testing.assert_allclose(q-p,np.tile([100,0],(len(p),1)))
        self.assertLess(len(p),441)
        self.assertAlmostEqual(reference_transfer(h,h)["p90"],0.,places=10)
        self.assertGreater(reference_transfer(np.eye(3),h)["p90"],90)
    def test_failure(self):
        self.assertFalse(reference_transfer(np.zeros((3,3)),np.eye(3))["success8"])
        self.assertFalse(reference_transfer(np.diag([1,0,1]),np.eye(3))["success16"])
    def test_inliers_and_spread(self):
        a=np.array([[10.,10.],[700,700],[10,10]])
        b=a+[[1,0],[9,0],[0,0]]
        np.testing.assert_array_equal(reference_inliers(a,b,np.eye(3)),[True,False,True])
        self.assertEqual(spread(a),{"distinct":2,"tiles":2})
