import unittest
import numpy as np
from visual_debias.subspace import trace_contrast_basis

class ContrastTests(unittest.TestCase):
    def test_content_direction_excluded(self):
        a=np.diag([5.,4.,1.]);b=np.diag([9.,.5,.5])
        u,e=trace_contrast_basis(a,b,1)
        np.testing.assert_allclose(u@u.T,np.diag([0.,1.,0.]),atol=1e-10)
        self.assertGreater(e[0],0)
        v,_=trace_contrast_basis(a*10,b*.2,1)
        np.testing.assert_allclose(v@v.T,u@u.T,atol=1e-10)
    def test_no_positive_direction(self):
        with self.assertRaises(ValueError):trace_contrast_basis(np.eye(3),np.eye(3),1)
        with self.assertRaises(ValueError):trace_contrast_basis(np.diag([1.,-1.,2.]),np.eye(3),1)
