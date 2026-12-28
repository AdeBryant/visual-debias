"""Common row-major feature-batch contract for immutable feature arrays."""
from __future__ import annotations
from dataclasses import dataclass
import operator
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import torch
import numpy as np


@dataclass(frozen=True)
class FeatureRowBatch:
    """A batch of decoded features and corresponding integer grid positions.

    These are reconstructed values, not original features. Grid positions are
    (y, x), distinct from optional physical/sample coordinates in the raw store.
    No implicit normalization, filtering of valid zero vectors, or reordering.
    """
    coordinates: np.ndarray
    values: np.ndarray


def _chunk_limit(chunk_rows):
    if isinstance(chunk_rows, (bool, np.bool_)):
        raise ValueError("chunk_rows must be a positive integer")
    try:
        n = operator.index(chunk_rows)
    except TypeError as exc:
        raise ValueError("chunk_rows must be a positive integer") from exc
    if n < 1:
        raise ValueError("chunk_rows must be a positive integer")
    return n


@dataclass(frozen=True)
class TorchFeatureRowBatch:
    """Raw reconstructed rows on a torch device; grid coordinates stay on CPU."""
    coordinates: np.ndarray
    values: "torch.Tensor"


