"""Measure comparable dense and row-striped NPY writes on existing real feature tiles.

Use a previously evaluated scene and its independently calibrated field. Fresh
process per run; no encoder, model or fitting time. Outputs remain local.
Windows peak working set requires optional psutil; Linux uses getrusage.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from visual_debias.cli import read_manifest
from visual_debias.tile_api import PositionField, apply_scene, mosaic_scene
from visual_debias.striped_mosaic import write_striped_mosaic


def peak_mib():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    scale = 2**20 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale


def worker(a):
    begin = time.perf_counter()
    pre = peak_mib()
    enc, shape, scenes = read_manifest(a.manifest)
    scene = next(scenes)
    if next(scenes, None) is not None:
        raise ValueError("Benchmark requires exactly one scene")
    field = PositionField.load(a.field)
    out = Path(a.output)
    if a.worker == "dense":
        out.mkdir(exist_ok=False)
        x, valid = mosaic_scene(apply_scene(scene, field, encoder_id=enc), taper=True)
        for name, arr in (("features.npy", x), ("valid.npy", valid)):
            with (out / name).open("xb") as f:
                np.save(f, arr, allow_pickle=False)
        # Dense reference uses comparable uncompressed arrays, not CLI NPZ compression.
        with (out / "metadata.json").open("x", encoding="utf-8") as f:
            json.dump({"scene_id": scene.scene_id, "canvas_shape": scene.canvas_shape,
                       "channels": x.shape[-1], "features": "features.npy",
                       "valid": "valid.npy", "encoder_id": enc, "corrected": True,
                       "strength": 1.0, "taper": True}, f)
    else:
        write_striped_mosaic(scene, out, field=field, encoder_id=enc,
                             taper=True, stripe_rows=a.stripe)
    elapsed = time.perf_counter() - begin
    return {"mode": a.worker, "seconds": elapsed, "peak_mib": peak_mib(),
            "pre_peak_mib": pre,
            "bytes": sum((out / name).stat().st_size for name in ("features.npy", "valid.npy")),
            "canvas": list(scene.canvas_shape), "tile_shape": list(shape),
            "source_tile_count": len(scene.tiles)}


def compare(dense, striped, stripe):
    a = np.load(dense / "features.npy", mmap_mode="r", allow_pickle=False)
    b = np.load(striped / "features.npy", mmap_mode="r", allow_pickle=False)
    va = np.load(dense / "valid.npy", mmap_mode="r", allow_pickle=False)
    vb = np.load(striped / "valid.npy", mmap_mode="r", allow_pickle=False)
    if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(va, vb):
        raise AssertionError("Shape/dtype/coverage mismatch")
    max_error = 0.
    for y in range(0, a.shape[0], stripe):
        s = slice(y, min(a.shape[0], y+stripe))
        if not np.isfinite(a[s]).all() or not np.isfinite(b[s]).all():
            raise AssertionError("Nonfinite features")
        max_error = max(max_error, float(np.max(np.abs(a[s] - b[s]))))
    if max_error > 1e-10:
        raise AssertionError("Dense-row-striped parity tolerance failed")
    return {"max_abs_difference": max_error, "covered": int(va.sum()),
            "shape": list(a.shape), "dtype": str(a.dtype)}


def experiment(a):
    if not 1 <= a.repeats <= 10 or a.stripe < 1:
        raise ValueError("Use 1–10 repeats and a positive stripe size")
    out = Path(a.output)
    out.mkdir(exist_ok=False)
    records, parity = [], []
    for rep in range(a.repeats):
        order = ("dense", "striped") if rep % 2 == 0 else ("striped", "dense")
        for mode in order:
            case = out / f"rep{rep}_{mode}"
            proc = subprocess.run([sys.executable, "-B", "-m", "scripts.benchmark_real_mosaic",
                                   "--manifest", a.manifest, "--field", a.field,
                                   "--output", str(case), "--stripe", str(a.stripe),
                                   "--worker", mode], check=True, capture_output=True, text=True)
            rec = json.loads(proc.stdout)
            records.append({"rep": rep, **rec})
            print(json.dumps(records[-1]), flush=True)
        parity.append(compare(out / f"rep{rep}_dense", out / f"rep{rep}_striped", a.stripe))
    med = {mode: {key: float(np.median([r[key] for r in records if r["mode"] == mode]))
                  for key in ("seconds", "peak_mib", "pre_peak_mib", "bytes")}
           for mode in ("dense", "striped")}
    result = {"evidence": "real cached-tile engineering benchmark, not independent accuracy",
              "platform": platform.system(), "memory_definition": "Windows peak working set" if sys.platform == "win32" else "process peak RSS",
              "timing_scope": "manifest/field load, aggregation and equivalent uncompressed NPY write; excludes encoder, fit, subprocess start and parity check; no disk-cache control",
              "stripe_rows": a.stripe, "records": records, "parity": parity, "median": med}
    with (out / "result.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(med), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("manifest", "field", "output"):
        p.add_argument("--"+f, required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--stripe", type=int, default=16)
    p.add_argument("--worker", choices=("dense", "striped"), help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        print(json.dumps(worker(a), allow_nan=False))
    else:
        experiment(a)
