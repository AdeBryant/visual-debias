# Reproduce the independent phase-5 comparisons

Run in a **new, empty working directory**, not in the repository itself.
All archives, model checkpoints, feature arrays and indices remain local.
These are research validation scripts, not a download-on-import package
feature. Inspect license terms before use; the provided code does not grant
rights to external model weights or datasets.

Install this repository's v0.3.0 source and a separate environment with
the actual dependencies used:
- Python 3.12; CPU PyTorch 2.6.0, Transformers 4.51.3, safetensors.
- NumPy 2.3.5, sklearn 1.8.0, Pillow, Faiss CPU 1.11.0,
  Zarr 3.0.8, Xarray 2025.6.1, Dask 2025.5.1 and psutil (Linux system test).
- `pip install -e /path/to/visual-debias`. No CUDA required for this run.

Supply authorized local official data/model files. The Oxford-IIIT Pet
[official download page](https://www.robots.ox.ac.uk/~vgg/data/pets/) gives
images.tar.gz (SHA256 67195c5e1c01f1ab5f9b6a5d22b8c27a580d896ece458917e61d459337fa318d)
and annotations.tar.gz (52425fb6de5c424942b7626b428656fcbd798db970a937df61750c0f1d358e91).
Place under `pets/`. DINOv2-S and CLIP-B/32 each need config.json and
model.safetensors in `dinov2/` and `clip/`. Revisions and official links
are listed in the [report](../../docs/comprehensive_validation.md).
The DINOv2 weights SHA256 is
ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1;
CLIP weights SHA256 is
99d28a652e6ec46629ab7047a0ac82c69b1fe11e0ce672c43af65d3a9a3fc05d.
These hashes identify the artifacts used, not a promise of model-license terms.

From the working directory, with `S=/path/to/visual-debias/scripts/validation_phase5`:

```bash
python "$S/prepare_pets.py"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 python "$S/extract_pets_features.py" --model dinov2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 python "$S/extract_pets_features.py" --model clip
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 python "$S/evaluate_pets_spatialpq.py" --model dinov2
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 python "$S/evaluate_pets_spatialpq.py" --model clip
```

The official split selection is frozen before reading any chosen image or mask.
A missing item is a failure, not an invitation to pick a more convenient one.
Output includes independent per-image metrics, exact same-code search parity,
and actual persisted bytes for collection and global dictionaries. The scripts
run sequentially, not concurrently using shared output paths.

For the additional LandCover.ai full-scene pilot (public **research** data
under its own license), selected source names and preprocessing are written
by `prepare_large.py` before a source image is read. The script needs network
range-read access to the official ZIP and selects only six sources; use
authorized local matching files under `large/images` and `large/masks` if
available. It computes file hashes, not a dataset reshare.

```bash
python "$S/prepare_large.py"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 python "$S/extract_large.py"
```

Run the existing `scripts.benchmark_array_backend` in the repository checkout
on the four train and two test pairs of feature/label NPY files listed in
`large/plan.json`. Use the absolute path to your working directory for each
feature pair and output path. Frozen flags:
`--rank 96 --block-size 16 --centroids 256 --samples-per-map 3000 --iterations 8 --seed 20261227 --chunk 64 --roi 32 --queries 20`;
output at your working directory's `large/cache-study-v1`.
Set OPENBLAS_NUM_THREADS=2 and OMP_NUM_THREADS=2. Then return to the working
directory and run:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python "$S/compare_real_suffix.py"
```

The Linux POSIX eviction advice is explicitly **advisory**, never a claim
that every operating system or filesystem drops all cache. Process
/proc/self/io read_bytes, suffix file-API bytes and elapsed time are separate
observations. RSS sampling is an engineering observation on the same fixed
query, not a precise allocator peak. No global page-cache flushing or
privileged operations are needed.

After the two frozen natural-image evaluations, the optional **additional
near-matched-total-byte** global control uses measured collection byte
budgets only to select its rank (not test accuracy):

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 python "$S/matched_storage_global.py"
```
