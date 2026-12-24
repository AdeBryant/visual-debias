import unittest
import numpy as np
from visual_debias.path_stability import path_gaps
from visual_debias.projection import unit_rows

class PathStabilityTests(unittest.TestCase):
    def test_same_endpoint_interior_flip(self):
        q=unit_rows([[.610140,.123783,.317666,.715189]])
        x=unit_rows([[.776718,.402398,.320576,.363340],[.528632,.516746,.023032,.673046]])
        a=q@x.T;b=q[:,:2]@x[:,:2].T;e=(x[:,:2]**2).sum(1);qe=(q[:,:2]**2).sum(1)
        v=path_gaps(a,b,e,qe,np.array([0]),[[0,0],[3,0]])
        for d in v.values():
            self.assertTrue(d["endpoint_agreement"][0])
            self.assertTrue(d["sample_escape"][0])
            self.assertFalse(d["certified"][0])
            self.assertLess(d["sample_gap"][0],0)
    def test_no_projection_and_ties(self):
        a=np.array([[.9,.8,.3],[.4,.4,.1]])
        v=path_gaps(a,np.zeros_like(a),np.zeros(3),np.zeros(2),np.array([0,0]),[[0,0],[1,0],[4,0]])
        np.testing.assert_array_equal(v["exact"]["certified"],[True,False])
        np.testing.assert_array_equal(v["basin"]["certified"],[True,True])
    def test_guard_and_explicit_dense_grid(self):
        rng=np.random.default_rng(23);q=unit_rows(rng.normal(size=(12,8)));x=unit_rows(rng.normal(size=(25,8)))
        a=q@x.T;b=q[:,:2]@x[:,:2].T;e=(x[:,:2]**2).sum(1);qe=(q[:,:2]**2).sum(1)
        p=a.argmax(1);coords=np.stack(np.divmod(np.arange(25),5),1)
        d=path_gaps(a,b,e,qe,p,coords)
        dense_min={k:np.full(len(q),np.inf) for k in d}
        for t in np.linspace(0,1,1001):
            mat=(a-t*b)/np.sqrt(1-t*e)
            s=1-np.sqrt(1-t)
            qq=q.copy();qq[:,:2]*=1-s;xx=x.copy();xx[:,:2]*=1-s
            np.testing.assert_allclose(mat/np.sqrt(1-t*qe[:,None]),unit_rows(qq)@unit_rows(xx).T,atol=1e-10)
            for k,mask in [("exact",np.arange(len(x))[None,:]!=p[:,None]),("basin",np.sum((coords[None,:,:]-coords[p,None,:])**2,2)>4)]:
                g=mat[np.arange(len(q)),p]-np.max(np.where(mask,mat,-np.inf),1)
                dense_min[k]=np.minimum(dense_min[k],g)
        for k,v in d.items():
            self.assertTrue(np.all(v["envelope_gap"]<=dense_min[k]+1e-10))
            self.assertTrue(np.all(dense_min[k]<=v["sample_gap"]+1e-10))
        e[0]=1
        with self.assertRaises(ValueError):path_gaps(a,b,e,qe,p,coords)
