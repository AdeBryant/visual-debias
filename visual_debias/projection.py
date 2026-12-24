"""Numerically guarded reference projection; not a novel method claim.

Features use the last axis as channels. Based on the mathematical idea of
INSID3 (Cuttano et al., CVPR 2026), independently implemented in NumPy.
"""
from dataclasses import dataclass
import numpy as np


def _features(x):
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-1] < 2 or not np.isfinite(arr).all():
        raise ValueError("Expected finite features with final channel axis >= 2")
    return arr


def unit_rows(x, min_norm=1e-12):
    arr = _features(x)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    if not np.isfinite(min_norm) or min_norm <= 0:
        raise ValueError("min_norm must be positive")
    if np.any(norms < min_norm):
        raise ValueError("Near-zero feature: normalization would hide collapse")
    return arr / norms


@dataclass(frozen=True)
class Basis:
    vectors: np.ndarray  # (channels, rank), orthonormal
    singular_values: np.ndarray
    numerical_rank: int
    tolerance: float


def fit_blank_basis(blank_features, rank: int) -> Basis:
    """Fit centered SVD to normalized patch features of a fixed blank input.

    The blank encoder input and preprocessing are supplied by the caller.
    Supports H x W x C or N x C; never silently clamps the requested rank.
    """
    f = unit_rows(blank_features)
    flat = f.reshape(-1, f.shape[-1])
    c = flat.shape[-1]
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or not 0 < rank < c:
        raise ValueError(f"Require integer 0 < rank < channels ({c})")
    centered = flat - flat.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    tol = float(s[0] * max(centered.shape) * np.finfo(centered.dtype).eps)
    numerical_rank = int(np.count_nonzero(s > tol))
    if rank > numerical_rank:
        raise ValueError(f"Requested rank {rank} exceeds numerical rank {numerical_rank}")
    return Basis(vt[:rank].T.copy(), s, numerical_rank, tol)


def remove_subspace(features, basis: Basis, strength: float = 1.0, *, min_norm=1e-8):
    """Return L2-normalized projected features AND pre-normalization norms.

    strength=0 gives normalized raw baseline; strength=1 gives orthogonal
    complement. Intermediate strengths are a control, not a novelty claim.
    """
    if not np.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    f = unit_rows(features)
    u = np.asarray(basis.vectors, dtype=np.float64)
    c = f.shape[-1]
    if u.ndim != 2 or u.shape[0] != c or not 0 < u.shape[1] < c:
        raise ValueError("Basis must have matching channels and rank < channels")
    if not np.isfinite(u).all() or not np.allclose(u.T @ u, np.eye(u.shape[1]), atol=1e-8, rtol=1e-8):
        raise ValueError("Basis is not orthonormal")
    y = f - strength * (f @ u) @ u.T
    norms = np.linalg.norm(y, axis=-1)
    return unit_rows(y, min_norm=min_norm), norms
