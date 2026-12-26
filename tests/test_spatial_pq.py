import unittest,tempfile,json
from pathlib import Path
import numpy as np
from visual_debias.spatial_pq import SpatialPQCodec,SpatialPQIndex,_PageReader

HERE=Path(__file__).resolve().parent
class TestSpatialPQ(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(133)
        cls.train=[rng.normal(size=(19,23,16)).astype(np.float32),rng.normal(size=(17,29,16)).astype(np.float32)]
        cls.codec=SpatialPQCodec.fit(cls.train,rank=8,block_size=7,centroids=16,samples_per_map=256,iterations=4,seed=123)
        cls.x=rng.normal(size=(37,41,16)).astype(np.float32)
    def setUp(self):
        self.t=tempfile.TemporaryDirectory(prefix="spatial-pq-test-",dir=HERE);self.d=Path(self.t.name);self.indices=[]
    def tearDown(self):
        for idx in self.indices:idx.close()
        self.t.cleanup()
    def index(self):
        idx=self.codec.encode(self.x,self.d/"index",batch_rows=133);self.indices.append(idx);return idx
    def test_round_trip_roi(self):
        idx=self.index();all_=idx.decode_roi(0,0,37,41)
        self.assertEqual(all_.shape,(37,41,16))
        np.testing.assert_allclose(idx.decode_roi(5,7,18,27),all_[5:18,7:27],rtol=1e-6,atol=1e-6)
        np.testing.assert_allclose(idx.decode_roi(36,40,37,41),all_[36:37,40:41],rtol=1e-6,atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(all_,axis=-1),1,rtol=1e-6,atol=1e-6)
        self.assertGreater(idx.storage_bytes,0)
    def test_certified_agrees_full_and_reconstruction(self):
        idx=self.index();rng=np.random.default_rng(45);map_=idx.decode_roi(0,0,37,41).reshape(-1,16)
        for q in list(rng.normal(size=(30,16)))+[map_[5],-map_[8]]:
            expected=idx.search(q,k=10,mode="full")
            res=idx.search(q,k=10)
            np.testing.assert_array_equal(res.coordinates,expected.coordinates)
            np.testing.assert_allclose(res.scores,expected.scores,rtol=1e-10,atol=1e-10)
            rawids=res.coordinates[:,0]*41+res.coordinates[:,1]
            np.testing.assert_allclose(res.scores,map_[rawids]@(q/np.linalg.norm(q)),atol=1e-6)
            self.assertGreaterEqual(res.candidate_count,10)
            self.assertGreater(res.range_requests,0)
            self.assertGreater(res.read_bytes,0)
    def test_every_point_and_ties(self):
        # Full tie: equal vectors must appear in raster-id order even though
        # physical storage is block-major. k can exceed the usual 100 seed.
        x=np.zeros((13,17,8),np.float32);x[...,0]=1
        basis=np.eye(8,dtype=np.float32)[:,:4];books=np.zeros((2,4,2),np.float32)
        idx=SpatialPQCodec(basis,books,5).encode(x,self.d/"tie");self.indices.append(idx)
        q=np.eye(8)[0]
        for k in [1,10,111,221]:
            a=idx.search(q,k);b=idx.search(q,k,mode="full")
            np.testing.assert_array_equal(a.coordinates,b.coordinates)
            np.testing.assert_array_equal(a.coordinates[:,0]*17+a.coordinates[:,1],np.arange(k))
            np.testing.assert_allclose(a.scores,1)
    def test_fixed_approx_budget(self):
        idx=self.index();r=idx.search(self.x[0,0],k=10,mode="approximate",candidate_budget=30)
        self.assertEqual(r.candidate_count,30)
        self.assertEqual(r.coordinates.shape,(10,2))
    def test_bad_queries_and_roi(self):
        idx=self.index()
        for q in [np.zeros(16),np.ones(17),np.full(16,np.nan),np.full(16,np.inf),np.full(16,1e308)]:
            with self.assertRaises(ValueError):idx.search(q)
        for k in [0,37*41+1,-1]:
            with self.assertRaises(ValueError):idx.search(self.x[0,0],k=k)
        with self.assertRaises(ValueError):idx.decode_roi(-1,0,1,1)
        with self.assertRaises(ValueError):idx.decode_roi(0,0,38,41)
    def test_save_load_and_refuse_overwrite(self):
        p=self.d/"codec.npz";self.codec.save(p);c=SpatialPQCodec.load(p)
        np.testing.assert_array_equal(c.basis,self.codec.basis);np.testing.assert_array_equal(c.books,self.codec.books)
        with self.assertRaises(FileExistsError):self.codec.save(p)
        idx=self.index()
        with self.assertRaises(FileExistsError):self.codec.encode(self.x,idx.path)
    def test_hash_corruption_and_truncation(self):
        idx=self.index();p=idx.path/"suffix.npy"
        with p.open("r+b") as f:f.seek(-1,2);x=f.read(1);f.seek(-1,2);f.write(bytes([x[0]^1]))
        with self.assertRaises(ValueError):SpatialPQIndex.open(idx.path)
        # damage another copy with truncation
        self.codec.encode(self.x,self.d/"second").close()
        p=self.d/"second"/"bounds.npy"
        with p.open("r+b") as f:f.truncate(100)
        with self.assertRaises(ValueError):SpatialPQIndex.open(self.d/"second")
    def test_invalid_calibration_and_incomplete(self):
        with self.assertRaises(ValueError):SpatialPQCodec(np.ones((16,8)),self.codec.books)
        with self.assertRaises(ValueError):self.codec.encode(np.zeros_like(self.x),self.d/"bad")
        self.assertFalse((self.d/"bad"/"index.json").exists())
        with self.assertRaises((ValueError,FileNotFoundError)):SpatialPQIndex.open(self.d/"bad")
    def test_page_reader_cross_page(self):
        p=self.d/"page.npy";a=np.random.default_rng(8).integers(0,255,(6500,7),dtype=np.uint8);np.save(p,a)
        with _PageReader(p) as rd:
            ids=np.array([0,1,570,571,572,573,599,1000,6499,571])
            np.testing.assert_array_equal(rd.rows(ids),a[ids])
            b=rd.bytes;r=rd.requests
            np.testing.assert_array_equal(rd.rows(ids),a[ids])
            self.assertEqual(rd.bytes,b);self.assertEqual(rd.requests,r)
            np.testing.assert_array_equal(rd.rows(np.array([],np.int64)),a[:0])
    def test_small_map_and_partial_block(self):
        x=self.x[:2,:3];idx=self.codec.encode(x,self.d/"small");self.indices.append(idx)
        a=idx.search(x[0,0],k=6);b=idx.search(x[0,0],k=6,mode="full")
        np.testing.assert_array_equal(a.coordinates,b.coordinates)
    def test_cuda_optional_calibration_encode(self):
        try:import torch
        except ImportError:self.skipTest("torch absent")
        if not torch.cuda.is_available():self.skipTest("CUDA unavailable")
        c=SpatialPQCodec.fit(self.train,rank=8,block_size=7,centroids=16,samples_per_map=256,iterations=4,seed=123,device="cuda")
        idx=c.encode(self.x,self.d/"cuda",device="cuda");self.indices.append(idx);q=self.x[13,17]
        np.testing.assert_array_equal(idx.search(q).coordinates,idx.search(q,mode="full").coordinates)
if __name__=="__main__":unittest.main()



