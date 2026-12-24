"""Model-independent spatial debiasing primitives (research prototype)."""
from .projection import Basis, fit_blank_basis, remove_subspace, unit_rows
from .metrics import evaluate_ranked_matches

__all__ = ["Basis", "fit_blank_basis", "remove_subspace", "unit_rows", "evaluate_ranked_matches"]
