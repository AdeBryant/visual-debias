import unittest
import numpy as np
from scripts.probe_registration_ranking import ranked_proposals

class RegistrationRankingTests(unittest.TestCase):
    def test_reordering_only(self):
        rng=np.random.default_rng(7)
        grid=np.stack(np.divmod(np.arange(25),5),1).astype(float)
        maps={k:rng.normal(size=(25,25)) for k in ("raw","blank_full","contrast_full","contrast_matched","random_full")}
        q=np.array([0,2,5,10,11,14,24])
        r=ranked_proposals(maps,q,grid,grid)
        self.assertEqual(len(r),17)
        for k,(a,b) in r.items():
            name=next(j for j in maps if k.startswith(j+"_"))
            p=maps[name][q].argmax(1)
            expected={tuple(x):tuple(y) for x,y in zip(grid[q],grid[p])}
            self.assertEqual({tuple(x):tuple(y) for x,y in zip(a,b)},expected)
