import unittest,tempfile,subprocess,sys,json
from pathlib import Path
import numpy as np
from visual_debias.spatial_pq import SpatialPQCodec,SpatialPQIndex
HERE=Path(__file__).resolve().parent
class TestInterface(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory(prefix="pq-interface-",dir=HERE);self.d=Path(self.t.name)
    def tearDown(self):self.t.cleanup()
    def test_cli_pipeline(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(21,25,16)).astype(np.float32);y=rng.normal(size=(29,31,16)).astype(np.float32)
        for n,a in [('train',x),('test',y),('q',y[10,11])]:np.save(self.d/(n+'.npy'),a)
        def run(*args):
            r=subprocess.run([sys.executable,"-B","-m","visual_debias.spatial_pq_cli",*map(str,args)],cwd=(HERE.parent if HERE.name=="tests" else HERE),capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr);return json.loads(r.stdout)
        run("fit",self.d/"train.npy","--output",self.d/"cal.npz","--rank","8","--centroids","16","--iterations","3")
        enc=run("encode",self.d/"test.npy","--calibration",self.d/"cal.npz","--output",self.d/"idx")
        self.assertEqual(enc["shape"],[29,31,16]);self.assertTrue(run("inspect",self.d/"idx")["verified"])
        run("roi",self.d/"idx","--bounds",2,3,7,9,"--output",self.d/"roi.npy")
        self.assertEqual(np.load(self.d/"roi.npy").shape,(5,6,16))
        a=run("search",self.d/"idx",self.d/"q.npy","--k",10,"--mode","certified")
        b=run("search",self.d/"idx",self.d/"q.npy","--k",10,"--mode","full")
        self.assertEqual(a["coordinates_yx"],b["coordinates_yx"])
        np.testing.assert_allclose(a["scores"],b["scores"],atol=1e-10)
    def test_gpu_backend_and_context(self):
        try:import torch
        except ImportError:self.skipTest("torch absent")
        if not torch.cuda.is_available():self.skipTest("CUDA unavailable")
        from visual_debias.spatial_pq_torch import TorchSpatialPQSearcher
        rng=np.random.default_rng(34);a=rng.normal(size=(35,37,16)).astype(np.float32)
        c=SpatialPQCodec.fit([a],rank=12,block_size=8,centroids=32,iterations=5,seed=17)
        with c.encode(a,self.d/"gpu") as idx:
            queries=rng.normal(size=(12,16))
            for prec in ("float64","float32"):
                with TorchSpatialPQSearcher(idx,precision=prec,chunk=127) as gpu:
                    resident=gpu.resident_bytes;gpu.cache_suffix();self.assertGreater(gpu.resident_bytes,resident)
                    for q in queries:
                        v=gpu.search(q,k=10);r=gpu.search(q,k=10,mode="full");cached=gpu.search(q,k=10,mode="cached")
                        np.testing.assert_array_equal(v.coordinates,r.coordinates);np.testing.assert_array_equal(v.coordinates,cached.coordinates)
                        np.testing.assert_allclose(v.scores,r.scores,atol=2e-6)
                        if prec=="float64":
                            cpu=idx.search(q,k=10)
                            np.testing.assert_array_equal(v.coordinates,cpu.coordinates)
                            np.testing.assert_allclose(v.scores,cpu.scores,atol=1e-9)
                    gpu.clear_suffix_cache();self.assertEqual(gpu.resident_bytes,resident)
            idx.close()
            with self.assertRaises(ValueError):idx.search(queries[0])
if __name__=="__main__":unittest.main()



