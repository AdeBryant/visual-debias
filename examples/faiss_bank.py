"""Optional CPU Faiss bridge for VisualDebias feature-bank persistence.

No Faiss dependency is imported by the core array library. IndexFlatL2 still
stores its own decoded FP32 copy. This example changes the bank ingestion,
not downstream queries, score semantics, or the Faiss search kernel.
"""
from __future__ import annotations
import numpy as np


def add_to_faiss_flat(index, array, *, metric, chunk_rows=4096):
    """Populate a new IndexFlatL2 from an already-open feature array.

    metric="L2": preserve reconstructed raw amplitudes (raw store only).
    metric="L2_normalized": apply Faiss's native row normalization; callers
    must also normalize queries and use the score convention of their model.
    Rows keep grid row-major order, skipping invalid sparse cells. If the
    application needs their positions, use array.iter_rows() to preserve the
    row-ID to grid-coordinate mapping. Returns number of rows added.
    """
    import faiss
    if not isinstance(index, faiss.IndexFlatL2) or index.ntotal != 0:
        raise ValueError("expected a new CPU Faiss IndexFlatL2")
    if index.d != array.shape[-1]:
        raise ValueError("feature dimension differs from Faiss index")
    if metric not in ("L2", "L2_normalized"):
        raise ValueError("choose L2 or L2_normalized explicitly")
    if metric == "L2" and array.representation != "lossy raw features":
        raise ValueError("raw L2 requires a raw-feature store")
    for batch in array.iter_rows(chunk_rows=chunk_rows):
        rows = np.ascontiguousarray(batch.values, dtype=np.float32)
        if metric == "L2_normalized":
            faiss.normalize_L2(rows)
        index.add(rows)
    return int(index.ntotal)

