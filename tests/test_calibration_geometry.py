import itertools
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from visual_debias.calibration_geometry import GridScene,plan_grid
from visual_debias.tile_api import FeatureScene,TileCalibrator
from visual_debias.cli import main

class GeometryPlanTests(unittest.TestCase):
    def test_documented_layouts(self):
        A=set(itertools.product((0,24,45),repeat=2))
        B=set(itertools.product((0,23,45),repeat=2))
        D=set(itertools.product((0,45),repeat=2))
        for name,origins,components,isolated,max_size in (
            ("D",D,2025,1764,4),("A",A,9,0,256),("B",B,1,0,2304),
            ("AB",A|B,1,0,2304),("jitter",{(0,0),(0,1),(1,0)},1,0,2304)):
            with self.subTest(name=name):
                report=plan_grid((48,48),[GridScene(name,(93,93),tuple(origins))])
                self.assertEqual(report["components"],components)
                self.assertEqual(report["isolated_positions"],isolated)
                self.assertEqual(report["max_component"],max_size)
                self.assertEqual(report["ready_for_calibration"],components==1)
    def test_masks_and_solver_parity(self):
        rng=np.random.default_rng(7)
        geometries=[]
        c=TileCalibrator("synthetic",(4,5))
        for i,origins in enumerate((((0,0),(1,1),(3,1)),((0,0),(0,1),(1,0)))):
            mask=rng.random((8,8))>.35
            tiles={o:rng.normal(size=(4,5,3)) for o in origins}
            c.add(FeatureScene(str(i),(8,8),(4,5),tiles,mask))
            geometries.append(GridScene(str(i),(8,8),tuple(origins),mask))
        stats=c.fit().stats
        plan=plan_grid((4,5),geometries)
        for k in ("components","min_component","max_component","matched_observations","overlap_pairs"):
            self.assertEqual(plan[k],stats[k],k)
        blocked=plan_grid((4,5),[GridScene("masked",(8,8),((0,0),(1,0)),np.zeros((8,8),bool))])
        self.assertFalse(blocked["ready_for_calibration"])
        self.assertEqual(blocked["isolated_positions"],20)
        # A fully connected union doesn't make an isolated scene fit-able.
        combined=plan_grid((4,5),geometries+[GridScene("single",(8,8),((0,0),))])
        self.assertFalse(combined["ready_for_calibration"])
        self.assertEqual(combined["scenes"][-1]["matched_observations"],0)
    def test_invalid_geometry(self):
        for scene in (GridScene("x",(8,8),((0,0),(0,0))),
                      GridScene("x",(8,8),((8,0),)),
                      GridScene("x",(8,8),((0,0),),np.zeros((8,8),np.uint8))):
            with self.assertRaises(ValueError):plan_grid((4,5),[scene])
        with self.assertRaises(ValueError):plan_grid((4,5),[])
    def test_cli_manifest_without_features(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/"plan.json";out=root/"out.json"
            p.write_text(json.dumps({"tile_shape":[4,4],"scenes":[{"id":"a","canvas_shape":[7,7],
              "tiles":[{"origin":[0,0]},{"origin":[3,3],"features":"nonexistent.npy"}]}]}),encoding="utf-8")
            with self.assertRaises(SystemExit) as cm:
                main(["plan-grid","--manifest",str(p),"--output",str(out),"--require-connected"])
            self.assertEqual(cm.exception.code,2)
            self.assertFalse(json.loads(out.read_text())["connected"])
            with self.assertRaises(FileExistsError):
                main(["plan-grid","--manifest",str(p),"--output",str(out)])
    def test_adapter_plan_without_weights(self):
        try:from PIL import Image
        except ImportError:self.skipTest("Pillow optional")
        from scripts.extract_dino_tiles import main as extract
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"source.png";out=Path(d)/"out.json"
            Image.new("RGB",(1488,1488)).save(p)
            extract(Namespace(images=[str(p)],output=str(out),tile=768,stride=368,plan_only=True))
            report=json.loads(out.read_text())
            self.assertEqual(report["components"],1)
            self.assertEqual(report["scenes"][0]["tile_count"],9)
            self.assertTrue(report["ready_for_calibration"])

if __name__=="__main__":unittest.main()
