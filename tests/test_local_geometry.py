import unittest
import numpy as np
from visual_debias.local_geometry import local_affine_support,choose_local

class LocalGeometryTests(unittest.TestCase):
    def test_affine_and_wrong_center(self):
        y,x=np.mgrid[:16,:16];g=np.stack((x.ravel(),y.ravel()),1).astype(float)
        t=g@np.array([[1.2,.2],[-.1,.8]])+np.array([5,2])
        q=np.array([6*16+6,9*16+8])
        v=t[:,None,:].copy()
        np.testing.assert_allclose(local_affine_support(v,q,(16,16)),1.)
        wrong=v.copy();wrong[q]+=5
        c=np.concatenate([wrong,v],1)
        p,s,idx=choose_local(c,q,(16,16))
        np.testing.assert_allclose(p,t[q]);np.testing.assert_array_equal(idx,[1,1])
        np.testing.assert_allclose(s,1.)
    def test_collinear_and_edge(self):
        y,x=np.mgrid[:16,:16];g=np.stack((x.ravel(),np.zeros(x.size)),1)[:,None,:]
        np.testing.assert_allclose(local_affine_support(g,np.array([8*16+8]),(16,16)),0.)
        with self.assertRaises(ValueError):local_affine_support(g,np.array([1]),(16,16))
