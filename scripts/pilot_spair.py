#!/usr/bin/env python
"""Optional frozen DINOv3 validation pilot, not the official INSID3 evaluator.

Requires independently acquired Meta repo/weights and official SPair-71k.
The grid-only diagnostic deliberately omits the official soft-argmax
refinement. Compare all arms under this same matcher, not paper PCK values.
"""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from visual_debias import fit_blank_basis, remove_subspace, evaluate_ranked_matches
from visual_debias.spair import validation_ids, pair_annotation, grid_centers, nearest_grid_ids


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", choices=["spair_val", "synthetic_fixture"], default="spair_val")
    p.add_argument("--spair", type=Path, required=True, help="SPair-71k root (contains Layout)")
    p.add_argument("--dinov3-repo", type=Path, required=True, help="Local official Meta checkout")
    p.add_argument("--upstream-revision", default=None, help="Verified commit of official ZIP checkout if no .git exists")
    p.add_argument("--weights", type=Path, required=True, help="Locally authorized weights")
    p.add_argument("--model", choices=["small", "base"], default="small")
    p.add_argument("--size", type=int, default=768)
    p.add_argument("--rank", type=int, default=20)
    p.add_argument("--per-category", type=int, default=12)
    p.add_argument("--seed", type=int, default=20261224)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    args = parse_args()
    if args.size < 48 or args.size % 16:
        raise ValueError("Image size must be a multiple of 16 and at least 48")
    width = 384 if args.model == "small" else 768
    if not 0 < args.rank < width:
        raise ValueError("Rank must be positive and smaller than model channel width")
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite an existing run")
    for path in (args.weights, args.dinov3_repo / "hubconf.py"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.evidence == "spair_val":
        full_ids = (args.spair / "Layout/large/val.txt").read_text().splitlines()
        if len([i for i in full_ids if i.strip()]) != 5384:
            raise ValueError("Expected official 5,384-pair validation manifest; synthetic inputs must be explicitly labeled")
    ids = validation_ids(args.spair, per_category=args.per_category, seed=args.seed)
    # Validate all data references before loading model or reserving GPU memory.
    for pair in ids:
        _, paths, *_ = pair_annotation(args.spair, pair)
        if not all(x.is_file() for x in paths):
            raise FileNotFoundError(f"Missing images for {pair}")
    import torch
    from PIL import Image
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device not available")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    model_name = "dinov3_vits16" if args.model == "small" else "dinov3_vitb16"
    # User-approved upstream code loaded locally, never fetched or redistributed here.
    sys.path.insert(0, str(args.dinov3_repo.resolve()))
    from dinov3.hub import backbones
    model = getattr(backbones, model_name)(pretrained=False)
    # Explicit tensor-only deserialization; no torch.hub cache copy or network access.
    state = torch.load(str(args.weights.resolve()), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model = model.eval().to(args.device)
    mean = torch.tensor([.485, .456, .406], device=args.device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=args.device)[None, :, None, None]

    def encode(rgb):
        x = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].to(args.device, dtype=torch.float32) / 255.
        with torch.inference_mode():
            f = model.get_intermediate_layers((x - mean) / std, n=1, reshape=True)[0]
        f = f[0].permute(1, 2, 0).float().cpu().numpy()
        if f.shape != (args.size // 16, args.size // 16, width):
            raise ValueError(f"Unexpected feature map {f.shape}")
        return f

    blank = encode(np.zeros((args.size, args.size, 3), dtype=np.uint8))
    basis = fit_blank_basis(blank, args.rank)

    @lru_cache(maxsize=64)
    def cached(path):
        # Within one run, full category-qualified path and shared preprocessing.
        with Image.open(path) as im:
            im = im.convert("RGB")
            image_size = im.size
            rgb = np.asarray(im.resize((args.size, args.size), Image.Resampling.BICUBIC))
        feature = encode(rgb)
        raw, raw_norm = remove_subspace(feature, basis, 0.)
        deb, deb_norm = remove_subspace(feature, basis, 1.)
        return image_size, raw.astype(np.float32), deb.astype(np.float32), float(deb_norm.min())

    rows = []
    for pair in ids:
        cat, paths, q, t, bbox_scale = pair_annotation(args.spair, pair)
        ss, sraw, sdeb, snorm = cached(str(paths[0].resolve()))
        ts, traw, tdeb, tnorm = cached(str(paths[1].resolve()))
        sc, tc = grid_centers(ss, sraw.shape[:2]), grid_centers(ts, traw.shape[:2])
        idx = nearest_grid_ids(q, sc)
        # Compare absolute normalized image position in target pixel units.
        src_as_target = (q + .5) * np.asarray(ts) / np.asarray(ss) - .5
        row = {"pair": pair, "category": cat, "min_debiased_norm": min(snorm, tnorm)}
        for tag, sf, tf in (("raw", sraw, traw), ("blank_svd", sdeb, tdeb)):
            row[tag] = evaluate_ranked_matches(sf.reshape(-1, width)[idx], tf.reshape(-1, width),
                                                tc, t, .10 * bbox_scale, source_xy=src_as_target,
                                                trap_radius=max(ts) / (args.size // 16), k=5)
        rows.append(row)

    def git_revision():
        if args.upstream_revision is not None:
            return args.upstream_revision
        try:
            return subprocess.check_output(["git", "-C", str(args.dinov3_repo), "rev-parse", "HEAD"],
                                           text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    summary = {}
    for arm in ("raw", "blank_svd"):
        summary[arm] = {key: float(np.mean([r[arm][key] for r in rows]))
                        for key in ("top1", "topk", "grid_oracle", "mean_top1_error")}
        # Trap denominator is query-based, deliberately separate from pair mean.
        eligible = sum(r[arm]["trap_eligible"] for r in rows)
        summary[arm]["trap_eligible"] = eligible
        summary[arm]["trap_rate"] = (sum(r[arm]["trap_eligible"] * (r[arm]["trap_rate"] or 0.)
                                               for r in rows) / eligible) if eligible else None
    result = {
        "evidence": args.evidence, "split": "val" if args.evidence == "spair_val" else "synthetic", "protocol": "grid-only pair-mean topk; not published PCK",
        "model": model_name, "weight_sha256": sha256_file(args.weights), "upstream_revision": git_revision(),
        "size": args.size, "rank": args.rank, "basis": "normalized black", "projection_dtype": "float64",
        "encoder_dtype": "float32 input, no autocast", "torch_version": torch.__version__,
        "device": args.device, "seed": args.seed, "per_category": args.per_category,
        "basis_singular_values": basis.singular_values.tolist(), "numerical_rank": basis.numerical_rank,
        "pair_ids": ids, "pair_count": len(ids), "feature_cache": str(cached.cache_info()),
        "summary": summary, "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
