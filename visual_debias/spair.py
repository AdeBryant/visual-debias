"""Locked validation-manifest and coordinate helpers for SPair-71k."""
import hashlib
import json
import os
import re
from urllib.parse import quote
from pathlib import Path
import numpy as np


def portable_annotation_name(pair):
    """Encode the colon in official IDs, which Windows treats as an ADS separator."""
    if not re.fullmatch(r"[A-Za-z0-9_]+-[A-Za-z0-9_]+-[A-Za-z0-9_]+:[A-Za-z0-9_]+", pair):
        raise ValueError(f"Invalid pair ID: {pair}")
    return quote(pair, safe="-_") + ".json"


def validation_ids(root, *, per_category=12, seed=20261224):
    """Only the official validation split; deterministic stratified pair subset."""
    root = Path(root)
    ids = [x.strip() for x in (root / "Layout/large/val.txt").read_text().splitlines() if x.strip()]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Empty or repeated validation pair IDs")
    if per_category < 1:
        raise ValueError("per_category must be positive")
    groups = {}
    for pair in ids:
        portable_annotation_name(pair)
        groups.setdefault(pair.rsplit(":", 1)[1], []).append(pair)
    def order(pair):
        return hashlib.sha256(f"{seed}:{pair}".encode()).hexdigest()
    return [p for cat in sorted(groups) for p in sorted(groups[cat], key=order)[:per_category]]


def pair_annotation(root, pair):
    """Resolve exact official validation JSON and category-qualified JPEG paths."""
    root = Path(root)
    portable = root / "PairAnnotation/val" / portable_annotation_name(pair)
    annotation = portable if portable.is_file() or os.name == "nt" else root / "PairAnnotation/val" / (pair + ".json")
    data = json.loads(annotation.read_text(encoding="utf-8"))
    stem, cat = pair.rsplit(":", 1)
    parts = stem.split("-")
    if len(parts) != 3 or data["category"] != cat:
        raise ValueError(f"Unrecognized pair or category mismatch: {pair}")
    names = [x + ".jpg" for x in parts[1:]]
    if any(data.get(k, n) != n for k,n in zip(("src_imname", "trg_imname"), names)):
        raise ValueError(f"Image filename mismatch: {pair}")
    images = [root / "JPEGImages" / cat / n for n in names]
    q, t = np.asarray(data["src_kps"], float), np.asarray(data["trg_kps"], float)
    box = np.asarray(data["trg_bndbox"], float)
    if q.ndim != 2 or q.shape[1] != 2 or t.shape != q.shape or not len(q) or box.shape != (4,):
        raise ValueError(f"Inconsistent annotation: {pair}")
    if not all(np.isfinite(x).all() for x in (q, t, box)):
        raise ValueError("Nonfinite annotations")
    scale = float(max(box[2] - box[0], box[3] - box[1]))
    if scale <= 0:
        raise ValueError("Invalid target bounding box")
    return cat, images, q, t, scale


def grid_centers(image_size, grid_shape):
    """Patch centers in original-image (x,y) pixel-center coordinates."""
    w, h = image_size
    gh, gw = grid_shape
    if min(w, h, gh, gw) <= 0:
        raise ValueError("Nonpositive image or grid size")
    x, y = np.meshgrid((np.arange(gw) + .5) * w / gw - .5,
                       (np.arange(gh) + .5) * h / gh - .5)
    return np.stack([x.ravel(), y.ravel()], axis=1)


def nearest_grid_ids(points, centers):
    points = np.asarray(points, dtype=float)
    centers = np.asarray(centers, dtype=float)
    return np.argmin(np.sum((points[:, None, :] - centers[None, :, :])**2, axis=-1), axis=1)
