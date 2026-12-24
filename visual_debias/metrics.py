"""Discrete token-grid retrieval diagnostics, distinct from official PCK."""
import numpy as np
from .projection import unit_rows


def evaluate_ranked_matches(source, target, target_xy, true_xy, tolerance, *,
                            source_xy=None, trap_radius=None, k=5):
    """Pair-level top-1/top-k hit rate and optional same-coordinate trap.

    Coordinates must be in a single declared, comparable frame; tolerance
    and trap_radius use its units. The trap denominator excludes queries whose
    true match is itself near the source coordinate. No interpolation/refinement.
    """
    q, t = unit_rows(source), unit_rows(target)
    if q.ndim != 2 or t.ndim != 2 or q.shape[1] != t.shape[1] or not len(q) or not len(t):
        raise ValueError("Expected nonempty QxC and TxC arrays with shared width")
    xy, gt = np.asarray(target_xy, float), np.asarray(true_xy, float)
    if xy.shape != (len(t), 2) or gt.shape != (len(q), 2):
        raise ValueError("Coordinates must be Tx2 and Qx2")
    if not np.isfinite(xy).all() or not np.isfinite(gt).all():
        raise ValueError("Coordinates must be finite")
    if not np.isfinite(tolerance) or tolerance < 0 or not isinstance(k, int) or not 1 <= k <= len(t):
        raise ValueError("Invalid tolerance or k")
    # Stable sort makes tied similarities deterministic.
    idx = np.argsort(-(q @ t.T), axis=1, kind="stable")[:, :k]
    dist = np.linalg.norm(xy[idx] - gt[:, None, :], axis=-1)
    oracle = np.min(np.linalg.norm(xy[None, :, :] - gt[:, None, :], axis=-1), axis=1)
    result = {
        "n_queries": len(q),
        "top1": float(np.mean(dist[:, 0] <= tolerance)),
        "topk": float(np.mean(np.any(dist <= tolerance, axis=1))),
        "k": k,
        "grid_oracle": float(np.mean(oracle <= tolerance)),
        "mean_top1_error": float(np.mean(dist[:, 0])),
    }
    if source_xy is not None:
        src = np.asarray(source_xy, float)
        if src.shape != gt.shape or not np.isfinite(src).all() or trap_radius is None or not np.isfinite(trap_radius) or trap_radius < 0:
            raise ValueError("Supply valid source_xy and trap_radius together")
        eligible = np.linalg.norm(src - gt, axis=-1) > trap_radius + tolerance
        wrong = dist[:, 0] > tolerance
        near_src = np.linalg.norm(xy[idx[:, 0]] - src, axis=-1) <= trap_radius
        result["trap_eligible"] = int(eligible.sum())
        result["trap_rate"] = float(np.mean((wrong & near_src)[eligible])) if eligible.any() else None
    return result
