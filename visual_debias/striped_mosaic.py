"""Bounded working-memory mosaics for precomputed aligned feature tiles.

No full feature canvas, normalized scene copy, or corrected scene copy is
allocated. Native tile-local weights and validity are preserved. The iterator
and writer use per-stripe accumulators in deterministic input-tile order.
"""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np

from .tile_api import _shape
from .tile_consistency import tile_weights
from .projection import unit_rows


def _prepare(scene, field, encoder_id, strength, stripe_rows):
    if not isinstance(scene.scene_id, str) or not scene.scene_id.strip():
        raise ValueError("Scene ID is required")
    H, W = _shape(scene.canvas_shape, 2, "canvas")
    h, w = _shape(scene.tile_shape, 2, "tile")
    if min(H, W, h, w) < 1 or h > H or w > W or not scene.tiles:
        raise ValueError("Invalid scene shapes or empty tiles")
    if isinstance(stripe_rows, bool) or not isinstance(stripe_rows, (int, np.integer)) or stripe_rows < 1:
        raise ValueError("stripe_rows must be a positive integer")
    stripe_rows = int(stripe_rows)
    mask = None if scene.valid is None else np.asarray(scene.valid)
    if mask is not None and (mask.shape != (H, W) or mask.dtype != np.bool_):
        raise ValueError("Valid mask must be boolean canvas grid")
    if field is not None:
        if field.tile_shape != (h, w):
            raise ValueError("Tile shape mismatch")
        if encoder_id != field.encoder_id:
            raise ValueError("Encoder identity mismatch; recalibrate")
        if not np.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("Strength must be in [0,1]")
    tiles = []
    seen = set()
    starts = defaultdict(list)
    stops = defaultdict(list)
    C = None
    for key, raw in scene.tiles.items():
        y, x = _shape(key, 2, "origin")
        if y < 0 or x < 0 or y + h > H or x + w > W:
            raise ValueError("Tile outside canvas")
        if (y, x) in seen:
            raise ValueError("Duplicate tile origin")
        seen.add((y, x))
        z = np.asarray(raw)
        if z.ndim == 2 and z.shape[0] == h*w:
            z = z.reshape(h, w, z.shape[-1])
        if z.ndim != 3 or z.shape[:2] != (h, w) or z.shape[-1] < 2:
            raise ValueError("Incorrect tile feature shape")
        if C is None:
            C = z.shape[-1]
        if z.shape[-1] != C:
            raise ValueError("Inconsistent feature channels")
        i = len(tiles)
        tiles.append((y, x, z))
        starts[y // stripe_rows].append(i)
        stops[(y+h-1) // stripe_rows + 1].append(i)
    if field is not None and field.vectors.shape != (h*w, C):
        raise ValueError("Field and feature shape mismatch")
    return H, W, h, w, C, stripe_rows, mask, tiles, starts, stops


def iter_mosaic_stripes(scene, *, field=None, encoder_id=None, strength=1.,
                        taper=False, stripe_rows=32):
    """Yield (first_row, float64 features, bool covered) for successive row blocks.

    With no field this matches mosaic_scene(scene); with a field it matches
    mosaic_scene(apply_scene(scene, field, ...)). Valid rows are checked and
    normalized on demand. Masked invalid and uncovered cells remain zero.
    Keep only one stripe in the consumer to obtain bounded working memory.
    Input tiles can be read-only memory maps (existing in-memory arrays remain
    the caller's memory). Mask and tile index metadata are retained.
    """
    H, W, h, w, C, r, mask, tiles, starts, stops = _prepare(
        scene, field, encoder_id, strength, stripe_rows)
    tw = tile_weights((h, w), taper)
    fv = None if field is None else field.vectors.reshape(h, w, C)
    active = set()
    for stripe, y0 in enumerate(range(0, H, r)):
        y1 = min(H, y0+r)
        for i in stops.get(stripe, ()):
            active.remove(i)
        active.update(starts.get(stripe, ()))
        sums = np.zeros((y1-y0, W, C), dtype=np.float64)
        weights = np.zeros((y1-y0, W), dtype=np.float64)
        # original insertion order matters for floating-point accumulation
        for i in sorted(active):
            y, x, tile = tiles[i]
            a, b = max(y0, y), min(y1, y+h)
            lo, hi = a-y, b-y
            loc = np.ones((b-a, w), bool) if mask is None else mask[a:b, x:x+w]
            if not loc.any():
                continue
            raw = tile[lo:hi][loc]
            q = unit_rows(raw, min_norm=1e-8)
            if fv is not None:
                # Mirror dense validate -> apply -> validate, including guards.
                q = unit_rows(q, min_norm=1e-8)
                q = unit_rows(q-strength*fv[lo:hi][loc], min_norm=1e-8)
                q = unit_rows(q, min_norm=1e-8)
            local = np.zeros((b-a, w, C), dtype=np.float64)
            local[loc] = q
            ww = tw[lo:hi]*loc
            sums[a-y0:b-y0, x:x+w] += local*ww[..., None]
            weights[a-y0:b-y0, x:x+w] += ww
        covered = weights > 0
        out = np.zeros(sums.shape, dtype=np.float64)
        if covered.any():
            out[covered] = unit_rows(sums[covered]/weights[covered, None], min_norm=1e-8)
        # Free accumulator and tile workspaces before suspending at the yield.
        del sums, weights
        yield y0, out, covered


def write_striped_mosaic(scene, output_dir, *, field=None, encoder_id=None,
                         strength=1., taper=False, stripe_rows=32):
    """Write a new directory: features.npy, valid.npy, then metadata.json.

    Serial NPY writes avoid a mapped or in-memory full output canvas. Existing
    directories are rejected. metadata.json is only written after successful
    completion; if a later stripe fails, files without metadata are incomplete.
    No automatic deletion/overwrite of an incomplete directory.
    """
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError(out)
    it = iter_mosaic_stripes(scene, field=field, encoder_id=encoder_id,
                             strength=strength, taper=taper, stripe_rows=stripe_rows)
    y0, first, valid = next(it)
    H, W = scene.canvas_shape
    C = first.shape[-1]
    out.mkdir(exist_ok=False)
    def header(f, shape, dtype):
        np.lib.format.write_array_header_2_0(f, {
            "shape": tuple(map(int, shape)), "fortran_order": False,
            "descr": np.lib.format.dtype_to_descr(np.dtype(dtype))})
        f.flush()
    with (out/"features.npy").open("xb") as f, (out/"valid.npy").open("xb") as v:
        header(f, (H,W,C), np.float64)
        header(v, (H,W), np.bool_)
        if y0 != 0:
            raise ArithmeticError("Invalid initial stripe")
        first.tofile(f)
        valid.tofile(v)
        rows = first.shape[0]
        del first, valid
        for y, features, mask in it:
            if y != rows:
                raise ArithmeticError("Non-contiguous stripes")
            features.tofile(f)
            mask.tofile(v)
            rows = y+features.shape[0]
        if rows != H:
            raise ArithmeticError("Incomplete striped mosaic")
    metadata = {"schema":1, "scene_id":scene.scene_id,
                "canvas_shape":list(map(int, scene.canvas_shape)),
                "tile_shape":list(map(int, scene.tile_shape)), "channels":int(C),
                "encoder_id":encoder_id, "corrected":field is not None,
                "strength":float(strength) if field is not None else None,
                "taper":bool(taper), "stripe_rows":int(stripe_rows),
                "features":"features.npy", "valid":"valid.npy"}
    with (out/"metadata.json").open("x", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, allow_nan=False)
    return metadata
