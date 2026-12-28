"""Model-independent spatial debiasing primitives (research prototype)."""
from .projection import Basis, fit_blank_basis, remove_subspace, unit_rows
from .metrics import evaluate_ranked_matches
from .spatial_pq import SpatialPQCodec, SpatialPQIndex, SearchResult

from .spatial_pq_collection import SpatialPQCollection
from .spatial_array import SpatialPQArray
from .adaptive_search import IOProfile, AdaptiveSearcher, CollectionSearcher

__all__ = ["Basis", "fit_blank_basis", "remove_subspace", "unit_rows", "evaluate_ranked_matches", "SpatialPQCodec", "SpatialPQIndex", "SearchResult", "SpatialPQCollection", "SpatialPQArray", "IOProfile", "AdaptiveSearcher", "CollectionSearcher"]

from .raw_feature import RawFeatureArray, RawSearchResult, write_raw_features, open_feature_array
__all__ += ["RawFeatureArray", "RawSearchResult", "write_raw_features", "open_feature_array"]

from .feature_rows import FeatureRowBatch, TorchFeatureRowBatch
__all__ += ["FeatureRowBatch", "TorchFeatureRowBatch"]
