import json, tempfile, unittest
from pathlib import Path
import numpy as np
from visual_debias.tile_api import FeatureScene, PositionField, apply_scene, mosaic_scene
from visual_debias.striped_mosaic import iter_mosaic_stripes, write_striped_mosaic
from visual_debias.cli import main


class StripedMosaicTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(83)
        H, W, h, w, C = 13, 9, 4, 4, 5
        mask = np.ones((H,W), bool)
        mask[0,0] = False
        mask[2,3] = False
        mask[9:11] = False
        # Reordered origins, four-way overlap, holes and an empty stripe.
        origins = [(2,3),(0,0),(2,0),(0,3),(9,5)]
        tiles = {}
        for i,(y,x) in enumerate(origins):
            arr = rng.normal(size=(h,w,C)).astype(np.float32)
            arr[~mask[y:y+h,x:x+w]] = np.nan
            tiles[(y,x)] = arr.reshape(h*w,C) if i%2 else arr
        return FeatureScene("test",(H,W),(h,w),tiles,mask), PositionField(
            .03*rng.normal(size=(h*w,C)),(h,w),"enc",("train",),{})

    def test_dense_parity_all_cases(self):
        scene, field = self.fixture()
        for f in (None, field):
            for strength in (0., .37, 1.):
                for taper in (False, True):
                    reference = mosaic_scene(scene if f is None else apply_scene(
                        scene, f, encoder_id="enc", strength=strength), taper=taper)
                    for r in (1, 3, 4, 5, 32):
                        with self.subTest(f=f is not None,strength=strength,taper=taper,stripe=r):
                            chunks = list(iter_mosaic_stripes(scene,field=f,encoder_id="enc" if f else None,
                                             strength=strength,taper=taper,stripe_rows=r))
                            np.testing.assert_allclose(np.concatenate([a for _,a,_ in chunks]), reference[0], atol=1e-13, rtol=1e-13)
                            np.testing.assert_array_equal(np.concatenate([m for _,_,m in chunks]), reference[1])
                            self.assertEqual([y for y,_,_ in chunks],list(range(0,13,r)))
                            self.assertTrue(np.all(reference[0][~reference[1]]==0))
        self.assertFalse(reference[1][6:9].any())

    def test_invalid_and_collapse(self):
        s,f=self.fixture()
        for kwargs in ({"stripe_rows":0},{"stripe_rows":True},{"field":f,"encoder_id":"bad"},
                       {"field":f,"encoder_id":"enc","strength":-1.}):
            with self.assertRaises(ValueError):list(iter_mosaic_stripes(s,**kwargs))
        z=np.ones((4,4,5));z[1,1]=0
        bad=FeatureScene("bad",(4,4),(4,4),{(0,0):z})
        with self.assertRaises(ValueError):list(iter_mosaic_stripes(bad,stripe_rows=1))
        z=np.ones((4,4,5))
        cf=PositionField(np.ones((16,5))/np.sqrt(5),(4,4),"e",("train",),{})
        with self.assertRaises(ValueError):list(iter_mosaic_stripes(
            FeatureScene("bad",(4,4),(4,4),{(0,0):z}),field=cf,encoder_id="e"))

    def test_writer_cli_memmap_and_no_overwrite(self):
        scene, f = self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); entries=[]
            for i,(origin,a) in enumerate(scene.tiles.items()):
                name=f"tile{i}.npy";np.save(root/name,a,allow_pickle=False)
                entries.append({"origin":origin,"features":name})
            np.save(root/"mask.npy",scene.valid,allow_pickle=False)
            manifest={"encoder_id":"enc","tile_shape":scene.tile_shape,"scenes":[{
                "id":scene.scene_id,"canvas_shape":scene.canvas_shape,"tiles":entries,"valid":"mask.npy"}]}
            (root/"scene.json").write_text(json.dumps(manifest),encoding="utf8")
            f.save(root/"f.npz")
            out=root/"out"
            main(["stitch","--manifest",str(root/"scene.json"),"--field",str(root/"f.npz"),
                  "--strength",".37","--taper","--stripe-rows","3","--output",str(out)])
            meta=json.loads((out/"metadata.json").read_text())
            self.assertEqual(meta["stripe_rows"],3)
            dense,valid=mosaic_scene(apply_scene(scene,f,encoder_id="enc",strength=.37),taper=True)
            np.testing.assert_allclose(np.load(out/"features.npy",mmap_mode="r",allow_pickle=False),dense,atol=1e-13)
            np.testing.assert_array_equal(np.load(out/"valid.npy",mmap_mode="r",allow_pickle=False),valid)
            with self.assertRaises(FileExistsError):write_striped_mosaic(scene,out)
            # A late invalid row must not produce a completion manifest.
            z=np.ones((4,4,5));z[-1]=0
            bad=FeatureScene("bad",(4,4),(4,4),{(0,0):z})
            with self.assertRaises(ValueError):write_striped_mosaic(bad,root/"partial",stripe_rows=1)
            self.assertFalse((root/"partial"/"metadata.json").exists())
