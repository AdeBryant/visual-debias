import unittest
import numpy as np
from visual_debias.tile_consistency import overlap_indices,stitch,fit_weighted_tile_field

class TileConsistencyTests(unittest.TestCase):
    def test_overlap_stitch_exact(self):
        h,w=5,6;g=np.stack(np.mgrid[:h,:w],-1).reshape(-1,2).astype(float)+1
        g/=np.linalg.norm(g,axis=1,keepdims=True)
        a,b,p=overlap_indices((0,0),(1,2),(4,4),(h,w))
        aa=g.reshape(h,w,2)[:4,:4].reshape(-1,2);bb=g.reshape(h,w,2)[1:5,2:6].reshape(-1,2)
        np.testing.assert_allclose(aa[a],g[p]);np.testing.assert_allclose(bb[b],g[p])
        tiles={(y,x):g.reshape(h,w,2)[y:y+4,x:x+4].reshape(-1,2) for y in (0,1) for x in (0,2)}
        for taper in (False,True):np.testing.assert_allclose(stitch(tiles,(h,w),(4,4),taper),g,atol=1e-7)
        with self.assertRaises(ValueError):stitch({(0,0):aa},(h,w),(4,4))
    def test_component_gauge(self):
        a=np.array([0,2]);b=np.array([1,3]);d=np.array([[2.,4.],[1.,3.]])
        f,s=fit_weighted_tile_field(5,a,b,d,[2.,1.])
        np.testing.assert_allclose(f[b]-f[a],d)
        np.testing.assert_allclose(f[[0,1]].mean(0),0)
        np.testing.assert_allclose(f[4],0)
        self.assertEqual(s["components"],3)
