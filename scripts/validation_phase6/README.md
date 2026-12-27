# Reproduce stage 6 on local authorized data

Use a new working directory outside the checkout, Python 3.12, CPU PyTorch
2.6.0, Transformers 4.51.3, NumPy, Pillow and safetensors; install this
repository with `python -m pip install -e /path/to/visual-debias`. No GPU
required. Source experiment files are not redistributed.

Provide the official DINOv2-S config.json and model.safetensors in
`dinov2-small/`, revision
8c0210022ead0e9012784aecff426ff6613bf835, model SHA256
ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1.
The preparation script downloads only the seven pre-selected source
imagery/mask pairs via HTTP range from the official LandCover.ai v1
research dataset, before image access writing the same fixed plan.
Honor dataset and model licenses; do not republish weights, data or
fitted/derived assets.

With `S=/path/to/visual-debias/scripts/validation_phase6`, from the
working directory:

```bash
python "$S/prepare_large6.py"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 python "$S/extract_large6.py"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python "$S/build_real_collection6.py"
```

Then use the following benchmark scripts **from the repository checkout**
with absolute paths to the working directory artifacts (here `P` means the
absolute path to the working directory's `large/stage6-v1`):

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m scripts.benchmark_collection_search --collection "$P/collection" --queries "$P/queries.npy" --output "$P/collection-benchmark.json" --max-open-scenes 3
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m scripts.benchmark_adaptive_io --index "$P/scene-00" --queries "$P/http-queries.npy" --output "$P/real-http-benchmark.json" --delays-ms .5 2 5
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m scripts.benchmark_adaptive_batch --index "$P/scene-00" --queries "$P/queries.npy" --output "$P/batch-http-benchmark.json" --delays-ms 2 5
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m scripts.benchmark_adaptive_io --index "$P/scene-00" --queries "$P/http-queries.npy" --output "$P/real-http-16mib.json" --delays-ms 2 5 --max-request-mib 16
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m scripts.benchmark_collection_search --collection "$P/collection" --queries "$P/http-queries.npy" --output "$P/collection-one-open.json" --max-open-scenes 1
```

Run sequentially on an otherwise idle machine. Actual timings vary by
hardware, cache and OS. See [the research report](../../docs/adaptive_search.md)
for limits, fixed seeds, exact compressed-score parity, and all measured
negative cases. The loopback HTTP test is controlled delay/rate emulation,
not an Internet or production object-store benchmark.
