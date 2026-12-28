"""Read-only array protocol for normalized SpatialPQ feature maps."""
from __future__ import annotations
from pathlib import Path
import hashlib
import threading
import operator
import numpy as np

from .spatial_pq import SpatialPQIndex
from .spatial_pq_collection import SpatialPQCollection


class SpatialPQArray:
    """Sliceable lazy HWC float32 reconstruction, backed by an immutable index.

    Accepts an index directory, or a collection directory with an explicit
    scene name. Values are lossy *unit-normalized* embeddings; this is not
    a raw-activation, writable, or lossless raster backend. Basic NumPy slicing
    only. The reader verifies bytes by default and owns its file handles.
    """
    dtype = np.dtype("float32")
    ndim = 3
    representation = "lossy unit-normalized features"

    def __init__(self, path, *, scene=None, verify=True):
        self.path = Path(path).resolve()
        self.scene = scene
        self.verify = bool(verify)
        self._lock = threading.RLock()
        self._index = None
        if scene is None:
            self._index = SpatialPQIndex.open(self.path,verify=verify,roi_only=True)
        else:
            self._index = SpatialPQCollection.open(self.path,verify=verify).open_index(scene,roi_only=True)
        self.shape = self._index.shape
        self.block_size = self._index.codec.block_size
        self.storage_bytes = self._index.storage_bytes
        self._identity = hashlib.sha256((self._index.path/"index.json").read_bytes()).hexdigest()

    def __enter__(self):
        if self._index is None:raise ValueError("array is closed")
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            if self._index is not None:
                self._index.close()
                self._index = None

    def __del__(self):
        if hasattr(self,"_lock"):
            self.close()

    def __getstate__(self):
        with self._lock:
            if self._index is None:raise ValueError("array is closed")
            return (str(self.path), self.scene, self.verify, self._identity)

    def __setstate__(self,state):
        path, scene, verify, identity = state
        self.__init__(path,scene=scene,verify=verify)
        if self._identity != identity:
            self.close()
            raise ValueError("index changed since graph construction")

    def __dask_tokenize__(self):
        return ("visual-debias-spatial-array-v1",str(self.path),self.scene,self.verify,self._identity)

    @property
    def chunks(self):
        return (min(self.block_size,self.shape[0]),min(self.block_size,self.shape[1]),self.shape[2])

    def __getitem__(self, key):
        if not isinstance(key,tuple):key=(key,)
        ellipses=sum(k is Ellipsis for k in key)
        if ellipses>1:raise IndexError("multiple ellipses")
        if ellipses:
            i=next(i for i,k in enumerate(key) if k is Ellipsis)
            key=key[:i]+(slice(None),)*(3-len(key)+1)+key[i+1:]
        key=key+(slice(None),)*(3-len(key))
        if len(key)!=3:raise IndexError("expected up to three indices")
        dims=[]
        for k,n in zip(key,self.shape):
            if isinstance(k,slice):
                a,b,c=k.indices(n);dims.append((range(a,b,c),False))
            elif not isinstance(k,(bool,np.bool_)):
                try:v=operator.index(k)
                except TypeError as e:raise IndexError("only integer/slice/ellipsis supported") from e
                if v<0:v+=n
                if not 0<=v<n:raise IndexError("index out of range")
                dims.append((range(v,v+1),True))
            else:raise IndexError("boolean indexing is unsupported")
        with self._lock:
            if self._index is None:raise ValueError("array is closed")
            if any(len(r)==0 for r,_ in dims):
                return np.empty(tuple(len(r) for r,integer in dims if not integer),dtype=self.dtype)
            y,x,c=dims[0][0],dims[1][0],dims[2][0]
            y0,y1=min(y[0],y[-1]),max(y[0],y[-1])+1
            x0,x1=min(x[0],x[-1]),max(x[0],x[-1])+1
            v=self._index.decode_roi(y0,x0,y1,x1)
            # Use axis-by-axis take only when needed, preserving NumPy basic
            # indexing semantics without any whole-index coordinate arrays.
            for axis,(r,off) in enumerate(((y,y0),(x,x0),(c,0))):
                if r.step==1:
                    sl=[slice(None)]*3;sl[axis]=slice(r[0]-off,r[-1]-off+1)
                    v=v[tuple(sl)]
                else:
                    v=np.take(v,np.arange(r.start,r.stop,r.step,dtype=np.int64)-off,axis=axis)
            axes=tuple(i for i,(_,integer) in enumerate(dims) if integer)
            return np.squeeze(v,axis=axes) if axes else v

    def iter_rows(self, *, chunk_rows=4096):
        """Yield decoded grid rows in row-major order without a full map read.

        Each batch contains at most chunk_rows vectors and integer grid
        positions. SpatialPQ values retain their normalized representation.
        """
        from .feature_rows import FeatureRowBatch, _chunk_limit
        chunk_rows = _chunk_limit(chunk_rows)
        with self._lock:
            if self._index is None:
                raise ValueError("array is closed")
        h, w, c = self.shape
        if w <= chunk_rows:
            step = max(1, chunk_rows // w)
            for y0 in range(0, h, step):
                y1 = min(h, y0 + step)
                arr = self[y0:y1, :, :].reshape(-1, c)
                flat = np.arange(y0 * w, y1 * w, dtype=np.int64)
                yield FeatureRowBatch(np.stack((flat // w, flat % w), axis=1), arr)
        else:
            for y in range(h):
                for x0 in range(0, w, chunk_rows):
                    x1 = min(w, x0 + chunk_rows)
                    arr = self[y, x0:x1, :].reshape(-1, c)
                    coords = np.stack((np.full(x1-x0, y, dtype=np.int64),
                                       np.arange(x0, x1, dtype=np.int64)), axis=1)
                    yield FeatureRowBatch(coords, arr)

    def as_dask(self, *, chunks=None):
        """Build a standard Dask array; explicit .compute() loads requested data."""
        import dask.array as da
        return da.from_array(self,chunks=self.chunks if chunks is None else chunks,
                             fancy=False,asarray=True,meta=np.empty((0,0,0),dtype=self.dtype))

