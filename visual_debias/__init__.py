"""Model-independent spatial debiasing primitives (research prototype)."""
from .projection import Basis, fit_blank_basis, remove_subspace, unit_rows
from .metrics import evaluate_ranked_matches
from .spatial_pq import SpatialPQCodec, SpatialPQIndex, SearchResult

__all__ = ["Basis", "fit_blank_basis", "remove_subspace", "unit_rows", "evaluate_ranked_matches", "SpatialPQCodec", "SpatialPQIndex", "SearchResult"]
