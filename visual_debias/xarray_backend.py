"""Optional Xarray backend for immutable SpatialPQ feature maps."""
import xarray as xr
from xarray.backends import BackendArray, BackendEntrypoint
from xarray.core import indexing
from .spatial_array import SpatialPQArray


class _Array(BackendArray):
    def __init__(self,source):
        self.source=source
        self.shape=source.shape
        self.dtype=source.dtype

    def __getitem__(self,key):
        return indexing.explicit_indexing_adapter(
            key,self.shape,indexing.IndexingSupport.BASIC,self.source.__getitem__)

    def __dask_tokenize__(self):
        return self.source.__dask_tokenize__()


class SpatialPQBackend(BackendEntrypoint):
    description = "Read-only lossy normalized spatial feature index"
    url = "https://github.com/AdeBryant/visual-debias"
    open_dataset_parameters = ("filename_or_obj","drop_variables","scene","verify")

    def open_dataset(self,filename_or_obj,*,drop_variables=None,scene=None,verify=True):
        source=SpatialPQArray(filename_or_obj,scene=scene,verify=verify)
        try:
            data=indexing.LazilyIndexedArray(_Array(source))
            var=xr.Variable(("y","x","feature"),data,
                            attrs={"representation":"lossy unit-normalized features",
                                   "coordinate_space":"native token grid"},
                            encoding={"preferred_chunks":dict(zip(("y","x","feature"),source.chunks))})
            ds=xr.Dataset({"embedding":var},attrs={"format":"SpatialPQ","readonly":"true"})
            if drop_variables is not None:ds=ds.drop_vars(drop_variables,errors="ignore")
            ds.set_close(source.close)
            return ds
        except Exception:
            source.close()
            raise
