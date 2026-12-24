"""Deterministic synthetic diagnostic; not empirical foundation-model evidence."""
import json
import numpy as np
from .projection import fit_blank_basis, remove_subspace
from .metrics import evaluate_ranked_matches


def run():
    # Signal and nuisance occupy deliberately separate subspaces.
    # Shift semantic identities by one position while position code stays fixed.
    n = 8
    semantic = np.eye(n)
    position = np.eye(n)
    blank = np.concatenate([np.zeros_like(position), position], axis=-1)
    source = np.concatenate([semantic, 2.0 * position], axis=-1)
    target = np.concatenate([np.roll(semantic, 1, axis=0), 2.0 * position], axis=-1)
    xy = np.stack([np.arange(n), np.zeros(n)], axis=1)
    gt = np.roll(xy, -1, axis=0)
    basis = fit_blank_basis(blank, n - 1)
    rows = {}
    for strength in (0., 1.):
        q, norm_q = remove_subspace(source, basis, strength)
        t, norm_t = remove_subspace(target, basis, strength)
        rows[str(strength)] = evaluate_ranked_matches(q, t, xy, gt, 0.01,
                                                        source_xy=xy, trap_radius=0.01, k=5)
        rows[str(strength)]["min_residual_norm"] = float(min(norm_q.min(), norm_t.min()))
    return {"evidence": "synthetic_only", "rank": n - 1, "results": rows}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
