import itertools
import json
import tempfile
import unittest
from pathlib import Path
from argparse import Namespace
import numpy as np
from scripts.extract_dino_tiles import origins, geometry, main

class DinoTileAdapterTests(unittest.TestCase):
    def test_cover(self):
        self.assertEqual(origins(93,48,24),[0,24,45])
        self.assertEqual(origins(93,48,45),[0,45])
        self.assertEqual(origins(48,48,24),[0])
        with self.assertRaises(ValueError):origins(100,48,49)

    def test_native_crop_exact_grid(self):
        pixels,valid,positions,meta=geometry(1500,1500,48,23,(1488,1488))
        self.assertEqual(pixels,(1488,1488))
        self.assertEqual(valid.shape,(93,93))
        self.assertTrue(valid.all())
        self.assertEqual(positions,tuple(itertools.product((0,23,45),repeat=2)))
        self.assertEqual(meta["original_pixels"],[1500,1500])
        self.assertEqual(meta["native_crop_pixels"],[0,0,1488,1488])
        _,default,positions0,meta0=geometry(1500,1500,48,23)
        self.assertEqual(default.shape,(94,94))
        self.assertFalse(default[-1,:].any())
        self.assertNotEqual(positions,positions0)
        self.assertIsNone(meta0["native_crop_pixels"])

    def test_explicit_mask_intersection(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"mask.npy"
            supplied=np.ones((5,5),bool);supplied[1,2]=False
            np.save(p,supplied,allow_pickle=False)
            _,valid,_,meta=geometry(65,66,2,1,valid_path=p)
            self.assertFalse(valid[1,2])
            self.assertFalse(valid[-1,:].any())
            self.assertFalse(valid[:,-1].any())
            self.assertEqual(int(valid.sum()),15)
            self.assertTrue(meta["explicit_mask"])
            np.save(p,np.ones((4,4),bool),allow_pickle=False)
            with self.assertRaises(ValueError):geometry(65,66,2,1,valid_path=p)
            np.save(p,np.ones((5,5),np.uint8),allow_pickle=False)
            with self.assertRaises(ValueError):geometry(65,66,2,1,valid_path=p)

    def test_invalid_crop(self):
        for crop in ((1504,1488),(1489,1488),(752,1488),(0,1488)):
            with self.subTest(crop=crop), self.assertRaises(ValueError):
                geometry(1500,1500,48,23,crop)

    def test_plan_explicit_crop_and_mask(self):
        try:from PIL import Image
        except ImportError:self.skipTest("Pillow optional")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/"source.png";out=root/"plan.json";mask=root/"valid.npy"
            Image.new("RGB",(1500,1500)).save(p)
            supplied=np.ones((93,93),bool);supplied[5:8,8:13]=False
            np.save(mask,supplied,allow_pickle=False)
            args=Namespace(images=[str(p)],output=str(out),tile=768,stride=368,
                           plan_only=True,native_crop=(1488,1488),valid_masks=[str(mask)])
            main(args)
            r=json.loads(out.read_text());s=r["scenes"][0]
            self.assertEqual(s["tile_count"],9)
            self.assertEqual(s["origins"],[list(x) for x in itertools.product((0,23,45),repeat=2)])
            self.assertEqual(s["valid_tokens"],93*93-15)
            self.assertEqual(s["original_pixels"],[1500,1500])
            self.assertEqual(s["native_crop_pixels"],[0,0,1488,1488])
            self.assertTrue(s["explicit_mask"])
            self.assertEqual(r["components"],1)
            with self.assertRaises(FileExistsError):main(args)
            args.valid_masks=[]
            with self.assertRaises(ValueError):main(args)

if __name__=="__main__":unittest.main()
