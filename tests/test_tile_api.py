import json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
from visual_debias.tile_api import FeatureScene,TileCalibrator,PositionField,audit_scene,apply_scene,mosaic_scene,neighboring_pairs
from visual_debias.cli import main

def scene(id,seed=1,mask=None):
    rng=np.random.default_rng(seed)
    a=rng.normal(size=(7,7,3));a/=np.linalg.norm(a,axis=-1,keepdims=True)
    truth=np.concatenate([a,np.zeros((7,7,1))],2)
    y,x=np.mgrid[:4,:4];bias=np.zeros((4,4,4));bias[:,:,3]=.4*((x+y)%2*2-1)
    origins=[(y,x) for y in (0,2,3) for x in (0,2,3)]
    tiles={p:(truth[p[0]:p[0]+4,p[1]:p[1]+4]+bias)/np.sqrt(1+.4**2) for p in origins}
    return FeatureScene(id,(7,7),(4,4),tiles,mask),truth

class TileAPITests(unittest.TestCase):
    def test_independent_calibration_stitch_save(self):
        train,_=scene("train");dev,truth=scene("dev",2)
        c=TileCalibrator("test/patch1",(4,4));c.add(train);f=c.fit()
        d=audit_scene(dev,f,encoder_id="test/patch1",retrieval_queries=8)
        self.assertGreater(d["retrieval"]["n"],0);self.assertEqual(d["retrieval"]["corrected"]["exact"],1.);self.assertGreater(d["raw_cosine_drift"],.01);self.assertLess(abs(d["corrected_cosine_drift"]),1e-12)
        with self.assertRaises(ValueError):audit_scene(train,f,encoder_id="test/patch1")
        with self.assertRaises(ValueError):f.apply(dev.tiles[(0,0)],encoder_id="wrong")
        with self.assertRaises(ValueError):f.apply(dev.tiles[(0,0)],encoder_id="test/patch1",strength=1.1)
        mos,valid=mosaic_scene(apply_scene(dev,f,encoder_id="test/patch1"),taper=True)
        self.assertTrue(valid.all());np.testing.assert_allclose(mos,truth,atol=1e-10)
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/"f.npz";f.save(p);g=PositionField.load(p)
            np.testing.assert_array_equal(g.vectors,f.vectors)
            with self.assertRaises(FileExistsError):f.save(p)
    def test_mask_and_pair_enumerator(self):
        m=np.ones((7,7),bool);m[0,0]=False
        s,_=scene("s",mask=m)
        _,v=mosaic_scene(s);self.assertFalse(v[0,0])
        coords=[(i,j) for i in range(0,15,3) for j in range(0,9,2)]
        expected={(a,b) for a in coords for b in coords if a<b and abs(a[0]-b[0])<4 and abs(a[1]-b[1])<4}
        self.assertEqual(set(neighboring_pairs(coords,(4,4))),expected)
    def test_cli(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)
            for sid in ("train","dev"):
                s,_=scene(sid);tiles=[]
                for i,(o,a) in enumerate(s.tiles.items()):
                    fn=f"{sid}_{i}.npy";np.save(path/fn,a)
                    tiles.append({"origin":o,"features":fn})
                (path/f"{sid}.json").write_text(json.dumps({"encoder_id":"demo","tile_shape":[4,4],"scenes":[{"id":sid,"canvas_shape":[7,7],"tiles":tiles}]}))
            field=path/"field.npz";out=path/"audit.json"
            main(["calibrate","--manifest",str(path/"train.json"),"--output",str(field)])
            main(["audit","--manifest",str(path/"dev.json"),"--field",str(field),"--output",str(out)])
            self.assertLess(abs(json.loads(out.read_text())[0]["corrected_cosine_drift"]),1e-12)
            mos=path/"mosaic.npz";main(["stitch","--manifest",str(path/"dev.json"),"--field",str(field),"--output",str(mos),"--taper"])
            with np.load(mos,allow_pickle=False) as v:self.assertTrue(v["valid"].all())
