import json
import pickle
import tempfile
import unittest
from pathlib import Path
import numpy as np
from visual_debias.raw_feature import RawFeatureArray,write_raw_features,open_feature_array

class RawTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        rng=np.random.default_rng(2026);self.x=rng.normal(size=(7,9,73)).astype(np.float32)
        self.x[2,1]=0
        self.mask=rng.uniform(size=(7,9))>.4;self.mask[2,1]=True
        self.coords=np.stack(np.mgrid[0:7,0:9],axis=-1).astype(np.int64)*32
    def tearDown(self):self.temp.cleanup()
    def make(self,bits=8,sparse=True):
        return write_raw_features(self.root/("s"+str(bits)+str(sparse)),self.x,bits=bits,
            valid=self.mask if sparse else None,coordinates=self.coords,chunk_rows=5,metadata={"model":"fixture"})
    def test_raw_and_sparse(self):
        for bits in (4,8):
            for sparse in (False,True):
                p=self.make(bits,sparse)
                with open_feature_array(p) as r:
                    self.assertEqual(r.shape,self.x.shape);self.assertEqual(r.metadata,{"model":"fixture"})
                    v=r[:];mask=self.mask if sparse else np.ones(self.mask.shape,bool)
                    self.assertTrue(np.array_equal(r.valid_roi(0,0,7,9),mask))
                    self.assertTrue(np.array_equal(r.coordinates_roi(0,0,7,9)[0][mask],self.coords[mask]))
                    self.assertTrue(np.array_equal(v[~mask],np.zeros_like(v[~mask])))
                    self.assertTrue(r.valid_roi(2,1,3,2)[0,0]);self.assertTrue(np.array_equal(v[2,1],np.zeros(73)))
                    self.assertLess(np.linalg.norm(v[mask]-self.x[mask])/np.linalg.norm(self.x[mask]),.15 if bits==4 else .015)
                    np.testing.assert_array_equal(r[::-2,1:8:2,::-3],v[::-2,1:8:2,::-3])
                    np.testing.assert_array_equal(r[-1,...,-1],v[-1,...,-1]);self.assertEqual(r[:0].shape,(0,9,73))
                    self.assertEqual(r.storage_bytes,sum(f.stat().st_size for f in p.iterdir()))
                    with self.assertRaises(IndexError):r[True]
    def test_exact_reconstructed_search(self):
        p=self.make(4)
        with RawFeatureArray(p) as r:
            rec=r[:][self.mask].astype(np.float64);q=self.x[1,2].astype(np.float64);ij=np.argwhere(self.mask)
            for m in ("cosine","l2"):
                if m=="cosine":s=rec@q/(np.maximum(np.linalg.norm(rec,axis=1),1e-30)*np.linalg.norm(q))
                else:s=-np.sum((rec-q)**2,axis=1)
                order=np.lexsort((np.arange(len(s)),-s))[:10]
                for chunk in (1,4,100):
                    got=r.search(q,k=10,metric=m,chunk_rows=chunk)
                    np.testing.assert_array_equal(got.coordinates,ij[order]);np.testing.assert_allclose(got.scores,s[order],rtol=1e-12,atol=1e-12)
    def test_identity_and_corruption(self):
        p=self.make();r=RawFeatureArray(p)
        pick=pickle.dumps(r);rec=r[1:3,4:6,:];r.close()
        with self.assertRaises(ValueError):r[:]
        with pickle.loads(pick) as rr:np.testing.assert_array_equal(rr[1:3,4:6,:],rec)
        with (p/"codes.npy").open("r+b") as f:
            f.seek(-1,2);s=f.read(1);f.seek(-1,2);f.write(bytes([s[0]^1]))
        with self.assertRaisesRegex(ValueError,"digest mismatch"):RawFeatureArray(p)
    def test_input_validation(self):
        p=self.make()
        with self.assertRaises(FileExistsError):self.make()
        with self.assertRaises(ValueError):write_raw_features(self.root/"bad",self.x,bits=3)
        with self.assertRaises(ValueError):write_raw_features(self.root/"bad",self.x,valid=np.zeros_like(self.mask))
        self.x[0,0,0]=np.inf
        with self.assertRaises(ValueError):write_raw_features(self.root/"bad",self.x)
        self.assertFalse((self.root/"bad").exists())
    def test_xarray_and_dask(self):
        try:import xarray as xr;import dask.array
        except ImportError:self.skipTest("optional arrays")
        from visual_debias.raw_xarray_backend import RawFeatureBackend
        p=self.make(4)
        with RawFeatureArray(p) as r:
            expected=r[:][1:6:2,2:7,:3]
            np.testing.assert_array_equal(r.as_dask(chunks=(2,3,73))[1:6:2,2:7,:3].compute(),expected)
        with xr.open_dataset(str(p),engine=RawFeatureBackend,chunks={"y":2,"x":3}) as ds:
            np.testing.assert_array_equal(ds.embedding.isel(y=slice(1,6,2),x=slice(2,7),feature=slice(0,3)).compute().values,expected)
            np.testing.assert_array_equal(ds.valid.isel(y=slice(None,None,-1),x=4).compute().values,self.mask[::-1,4])


