import unittest
import numpy as np
from visual_debias.geo_ambiguity import group_siblings,geometry_example

class GeoAmbiguityTests(unittest.TestCase):
    def test_group_and_unrestricted_output(self):
        self.assertEqual(group_siblings(2,{"2":[0,0],"3":[5,0],"4":None},[[2,3,4]]),[3])
        c=np.array([[0,0],[5,0],[20,0]])
        # Outside group wins, but restricted group diagnostic is correct.
        r=geometry_example([.7,.2,.9],c,[0,0],[[5,0]],1.)
        self.assertFalse(r["hit"]);self.assertFalse(r["sibling_only"]);self.assertTrue(r["oracle_group"])
        r=geometry_example([.2,.9,.7],c,[0,0],[[5,0]],1.)
        self.assertTrue(r["sibling_only"]);self.assertFalse(r["oracle_group"])
        self.assertIsNone(geometry_example([.7,.2,.9],c,[0,0],[[.1,0]],1.)["oracle_group"])
