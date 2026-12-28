"""Optional Xarray backend for raw-feature arrays, including exact validity mask."""
import numpy as np
import xarray as xr
from xarray.backends import BackendArray, BackendEntrypoint
from xarray.core import indexing
from .raw_feature import RawFeatureArray
from .xarray_backend import _Array

class _Mask(BackendArray):
    dtype=np.dtype("bool")
    def __init__(self,source):
        self.source=source;self.shape=source.shape[:2]
    def _get(self,key):
        dims=[]
        for k,n in zip(key,self.shape):
            if isinstance(k,slice):dims.append((range(*k.indices(n)),False));continue
            v=int(k);v=v+n if v<0 else v
            if not 0<=v<n:raise IndexError(v)
            dims.append((range(v,v+1),True))
        if any(not len(r) for r,_ in dims):return np.empty(tuple(len(r) for r,i in dims if not i),bool)
        y,x=[r for r,_ in dims];y0=min(y[0],y[-1]);x0=min(x[0],x[-1])
        a=self.source.valid_roi(y0,x0,max(y[0],y[-1])+1,max(x[0],x[-1])+1)
        a=np.take(np.take(a,np.arange(y.start,y.stop,y.step)-y0,axis=0),np.arange(x.start,x.stop,x.step)-x0,axis=1)
        axes=tuple(i for i,(_,integer) in enumerate(dims) if integer)
        return np.squeeze(a,axis=axes) if axes else a
    def __getitem__(self,key):
        return indexing.explicit_indexing_adapter(key,self.shape,indexing.IndexingSupport.BASIC,self._get)
    def __dask_tokenize__(self):return ("raw-feature-mask",self.source.__dask_tokenize__())

class RawFeatureBackend(BackendEntrypoint):
    description="Read-only lossy raw features with exact validity mask"
    url="https://github.com/AdeBryant/visual-debias"
    open_dataset_parameters=("filename_or_obj","drop_variables","verify")
    def open_dataset(self,filename_or_obj,*,drop_variables=None,verify=True):
        source=RawFeatureArray(filename_or_obj,verify=verify)
        try:
            data=indexing.LazilyIndexedArray(_Array(source))
            var=xr.Variable(("y","x","feature"),data,
                attrs={"representation":"lossy raw features","quantization_bits":source.bits},
                encoding={"preferred_chunks":dict(zip(("y","x","feature"),source.chunks))})
            mask=xr.Variable(("y","x"),indexing.LazilyIndexedArray(_Mask(source)),
                attrs={"description":"True = stored cell, including valid zero vectors"},
                encoding={"preferred_chunks":dict(zip(("y","x"),source.chunks[:2]))})
            ds=xr.Dataset({"embedding":var,"valid":mask},attrs={"format":"raw-feature","readonly":"true"})
            if drop_variables is not None:ds=ds.drop_vars(drop_variables,errors="ignore")
            ds.set_close(source.close);return ds
        except Exception:
            source.close();raise


