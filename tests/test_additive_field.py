import unittest
import numpy as np
from visual_debias.additive_field import translation_edges,fit_field,match_field_rms,field_rms,correct_field

class AdditiveFieldTests(unittest.TestCase):
    def test_exact_connected_solution(self):
        rng=np.random.default_rng(42);f=rng.normal(size=(20,3));f-=f.mean(0)
        a,b=zip(*(translation_edges((4,5),dy,dx) for dy,dx in [(0,1),(1,0),(0,-2)]))
        a=np.concatenate(a);b=np.concatenate(b)
        got,stats=fit_field(20,a,b,f[b]-f[a])
        np.testing.assert_allclose(got,f,atol=1e-10)
        self.assertLess(stats["relative_residual"],1e-10)
        np.testing.assert_allclose(fit_field(20,b,a,f[a]-f[b])[0],f,atol=1e-10)
        self.assertAlmostEqual(field_rms(match_field_rms(2*f,f)),field_rms(f))
    def test_disconnected_and_collapse(self):
        with self.assertRaises(ValueError):fit_field(4,np.array([0,2]),np.array([1,3]),np.zeros((2,2)))
        with self.assertRaises(ValueError):correct_field(np.eye(2),np.eye(2))
