import unittest
import numpy as np
from visual_debias.gallery_metrics import score_gallery,choose_threshold,summarize

class GalleryTests(unittest.TestCase):
    def test_duplicates_and_absent(self):
        # Larger gallery contains two independent encodings of the same patch.
        q=np.array([[0,1,2],[0,1,3],[2,0,0]])
        g=np.array([[0,1,2],[0,0,0],[0,1,2],[1,1,3]])
        s=np.array([[.8,.7,.9,.6],[.6,.2,.5,.3],[.7,.1,.2,.6]])
        a=score_gallery(s[:,:2],q,g[:2]);b=score_gallery(s,q,g)
        self.assertEqual(a["ntrue"].tolist(),[1,0,0])
        self.assertEqual(b["ntrue"].tolist(),[2,0,0])
        self.assertTrue(b["correct"][0]);self.assertFalse(b["correct"][1])
        self.assertAlmostEqual(b["best_false"][0],.7)
        self.assertTrue(np.all(b["top"]>=a["top"]))
        r=summarize(b,np.array([0,1,3]),.65)
        self.assertEqual(r["accepted_correct"],1.)
        self.assertEqual(r["false_accept_near_absent"],0.)
        self.assertEqual(r["false_accept_other_absent"],1.)
        self.assertEqual(r["n_positive_multiple"],1)
        with self.assertRaises(ValueError):summarize(b,np.array([0,0,3]),.65)
    def test_threshold_and_ties(self):
        groups=[np.linspace(0,.9,100),np.ones(20)*.8]
        t=choose_threshold(groups,.05)
        for x in groups:self.assertLessEqual((x>t).mean(),.05)
        # First occurrence wins score ties; correctness is evaluated afterwards.
        z=score_gallery([[1.,1.]],[[0,1,2]],[[1,1,2],[0,1,2]])
        self.assertFalse(z["correct"][0])
        self.assertEqual(z["ntrue"][0],1)
    def test_geometry_validation(self):
        with self.assertRaises(ValueError):score_gallery([[np.nan]],[[0,0,0]],[[0,0,0]])
if __name__=="__main__":unittest.main()
