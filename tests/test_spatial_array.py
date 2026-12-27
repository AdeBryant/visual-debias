import pickle
import tempfile
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
from visual_debias import SpatialPQCodec,SpatialPQIndex,SpatialPQCollection,SpatialPQArray


class TestSpatialArray(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = Path(self.tmp.name)
        rng=np.random.default_rng(46)
        self.train=rng.normal(size=(23,37,24)).astype(np.float32)
        self.test=rng.normal(size=(27,41,24)).astype(np.float32)
        self.codec=SpatialPQCodec.fit([self.train],rank=16,block_size=7,centroids=16,iterations=3)
        with self.codec.encode(self.test,self.p/"index") as idx:
            self.full=idx.decode_roi(0,0,27,41)
            # independent check of arithmetic addressing vs original lookup
            for y,x in [(0,0),(7,13),(26,40),(21,35)]:
                row=idx.inverse[y*41+x]
                block=idx.block_ids[row]
                cc=np.r_[idx.prefix[row],idx.suffix[row]]
                coeff=idx.codec.books[np.arange(idx.codec.groups),cc].reshape(-1).astype(np.float64)
                z=(idx.anchors[block].astype(np.float64)+coeff@idx.codec.basis.astype(np.float64).T)/idx.bounds[row,0]
                np.testing.assert_allclose(self.full[y,x],z.astype(np.float32),atol=1e-7)
        with self.codec.encode(self.train,self.p/"other"):pass
        SpatialPQCollection.pack({"a":self.p/"index","b":self.p/"other"},self.p/"collection")

    def tearDown(self):
        self.tmp.cleanup()

    def test_basic_slices_and_no_full_geometry(self):
        with SpatialPQArray(self.p/"index") as a:
            self.assertEqual(a.shape,self.full.shape)
            self.assertIsNone(a._index.order)
            self.assertIsNone(a._index.inverse)
            self.assertIsNone(a._index.block_ids)
            for key in [
                (slice(6,25,2),slice(4,39,3),slice(None,None,-2)),
                (-1,-3,slice(1,4)),(4,5,6),(slice(None,None,-1),slice(None,None,-1),2),
                (slice(20,20),slice(None),5),(Ellipsis,4), (slice(None),Ellipsis),
                (slice(13,4),3,4)]:
                np.testing.assert_allclose(a[key],self.full[key],rtol=1e-6,atol=1e-7)
            with self.assertRaises(IndexError):a[[1,2]]
            with self.assertRaises(IndexError):a[999]
            with self.assertRaises(ValueError):a._index.search(self.test[0,0])
        with self.assertRaises(ValueError):a[0,0]

    def test_collection_pickle_threads(self):
        with SpatialPQArray(self.p/"collection",scene="a") as a:
            with pickle.loads(pickle.dumps(a)) as b:
                np.testing.assert_allclose(b[3:19,5:33],self.full[3:19,5:33],atol=1e-7)
            with ThreadPoolExecutor(3) as e:
                res=list(e.map(lambda y:a[y:y+4,5:9],range(8)))
            for y,v in enumerate(res):
                np.testing.assert_allclose(v,self.full[y:y+4,5:9],atol=1e-7)

    def test_dask_sliced_computation(self):
        try:import dask.array
        except ImportError:self.skipTest("Dask is optional")
        with SpatialPQArray(self.p/"index") as a:
            # Verify graph construction and selection don't load the whole map.
            with patch.object(a._index,"decode_roi",wraps=a._index.decode_roi) as read:
                x=a.as_dask(chunks=(7,7,24))
                self.assertEqual(read.call_count,0)
                roi=x[1:3,2:4].compute(scheduler="threads")
                self.assertEqual(read.call_count,1)
                self.assertEqual(read.call_args.args,(0,0,7,7))
                np.testing.assert_allclose(roi,self.full[1:3,2:4],atol=1e-7)
            # Actual Dask computation with chunk-wise reduction.
            np.testing.assert_allclose(x.mean(axis=(0,1)).compute(),self.full.mean(axis=(0,1)),atol=1e-6)

    def test_xarray_backend(self):
        try:import xarray as xr
        except ImportError:self.skipTest("Xarray is optional")
        from visual_debias.xarray_backend import SpatialPQBackend
        # Entry point is tested after installation; the backend object also
        # works when running from a source checkout.
        engine="spatialpq" if "spatialpq" in xr.backends.list_engines() else SpatialPQBackend
        with xr.open_dataset(self.p/"index",engine=engine) as ds:
            self.assertEqual(ds.embedding.dims,("y","x","feature"))
            np.testing.assert_allclose(ds.embedding.isel(y=slice(1,12),x=slice(2,22),feature=[2,7]).values,self.full[1:12,2:22][:,:,[2,7]],atol=1e-7)
        try:import dask.array
        except ImportError:self.skipTest("Dask is optional")
        with xr.open_dataset(self.p/"collection",engine=engine,chunks={"y":7,"x":7},backend_kwargs={"scene":"a"}) as ds:
            self.assertIsInstance(ds.embedding.data,dask.array.Array)
            np.testing.assert_allclose(ds.embedding.isel(y=slice(2,18),x=slice(6,19)).mean("feature").compute(),self.full[2:18,6:19].mean(-1),atol=1e-7)


if __name__=="__main__":unittest.main()
