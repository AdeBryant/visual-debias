import tempfile,unittest,subprocess,sys,json
from pathlib import Path
import numpy as np
from visual_debias.spatial_pq import SpatialPQCodec,SpatialPQIndex
from visual_debias.spatial_pq_collection import SpatialPQCollection
HERE=Path(__file__).resolve().parent
class TestCollection(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory(dir=HERE,prefix="pq-collection-");self.d=Path(self.t.name)
        rng=np.random.default_rng(18);self.x=rng.normal(size=(19,23,24)).astype(np.float32);self.y=rng.normal(size=(21,25,24)).astype(np.float32)
        self.codec=SpatialPQCodec.fit([self.x],rank=16,block_size=7,centroids=32,samples_per_map=256,iterations=3)
        for key,v in [('one',self.x),('two',self.y)]:
            with self.codec.encode(v,self.d/key):pass
    def tearDown(self):self.t.cleanup()
    def pack(self):return SpatialPQCollection.pack({'one':self.d/'one','two':self.d/'two'},self.d/'packed')
    def test_pack_lossless(self):
        coll=self.pack()
        with SpatialPQIndex.open(self.d/'one') as a,SpatialPQIndex.open(self.d/'two') as b:
            old=a.storage_bytes+b.storage_bytes
        self.assertLess(coll.storage_bytes,old)
        self.assertFalse((coll.path/'scenes'/'one'/'books.npy').exists())
        for key,z in [('one',self.x),('two',self.y)]:
            with coll.open_index(key) as a,SpatialPQIndex.open(self.d/key) as b:
                np.testing.assert_array_equal(a.decode_roi(2,3,10,11),b.decode_roi(2,3,10,11))
                for q in z.reshape(-1,24)[:5]:
                    r=a.search(q);s=b.search(q)
                    np.testing.assert_array_equal(r.coordinates,s.coordinates);np.testing.assert_array_equal(r.scores,s.scores)
        with self.assertRaises(ValueError):SpatialPQIndex.open(coll.path/'scenes'/'one')
    def test_cli_collection(self):
        def run(*args):
            r=subprocess.run([sys.executable,"-B","-m","visual_debias.spatial_pq_cli",*map(str,args)],cwd=(HERE.parent if HERE.name=="tests" else HERE),capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            return json.loads(r.stdout)
        dest=self.d/"packed"
        a=run("pack","--scene",f"one={self.d/'one'}","--scene",f"two={self.d/'two'}","--output",dest)
        self.assertEqual(set(a["scenes"]),{"one","two"})
        self.assertEqual(a["storage_bytes"],run("collection-info",dest)["storage_bytes"])
        self.assertTrue(run("inspect",dest,"--scene","one")["verified"])
        run("roi",dest,"--scene","one","--bounds",0,0,4,5,"--output",self.d/"roi.npy")
        with SpatialPQIndex.open(self.d/"one") as idx:
            np.testing.assert_array_equal(np.load(self.d/"roi.npy"),idx.decode_roi(0,0,4,5))
        np.save(self.d/"query.npy",self.x[0,0])
        v=run("search",dest,self.d/"query.npy","--scene","one")
        w=run("search",self.d/"one",self.d/"query.npy")
        self.assertEqual(v["coordinates_yx"],w["coordinates_yx"])
        self.assertEqual(v["scores"],w["scores"])
    def test_pack_rejects_different_dictionary(self):
        other=SpatialPQCodec.fit([self.y],rank=16,block_size=7,centroids=32,seed=13,iterations=3)
        with other.encode(self.y,self.d/'different'):pass
        with self.assertRaises(ValueError):SpatialPQCollection.pack({'a':self.d/'one','b':self.d/'different'},self.d/'bad')
        self.assertFalse((self.d/'bad').exists())
    def test_invalid_paths_and_corruption(self):
        with self.assertRaises(ValueError):SpatialPQCollection.pack({'../bad':self.d/'one'},self.d/'bad')
        coll=self.pack()
        with self.assertRaises(KeyError):coll.open_index('missing')
        p=coll.path/'dictionary'/'books.npy'
        with p.open('r+b') as f:f.seek(-1,2);v=f.read(1);f.seek(-1,2);f.write(bytes([v[0]^1]))
        with self.assertRaises(ValueError):SpatialPQCollection.open(coll.path)
if __name__=='__main__':unittest.main()

