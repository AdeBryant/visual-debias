# VisualDebias | 视觉基础模型可控空间去偏

Research prototype, private development. This project asks when frozen visual descriptors are overly sensitive to absolute image location, and whether a small one-pass feature correction can suppress spurious position matches while retaining useful geometry.

**Status (2026-12-25):** frozen DINOv3 experiments on 216 SPair validation pairs and 10 Oxford real-view pairs; matched energy controls, semantic and geometric diagnostics, selective confidence, and a conservative continuous-strength audit. Universal feature deletion and continuous confidence ranking did not pass the joint practical gates; do not treat these as a new superior algorithm. Independent holdout remains sealed. See [long-term roadmap](docs/long_term_roadmap.md), [matched shams](docs/anchor_shams_2026-12-25.md) and [continuous path](docs/continuous_path_2026-12-25.md).

## Run the independent CPU core

Python 3.10+, NumPy.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m visual_debias.demo
```

Synthetic test deliberately separates position from content and shifts the latter; it validates the implementation, not model performance.

## Optional first real-data diagnostic

Obtain the [official DINOv3 checkout and checkpoint](https://github.com/facebookresearch/dinov3) under its own terms and the [official SPair-71k archive](https://cvlab.postech.ac.kr/research/SPair-71k/) separately. Install the appropriate PyTorch and DINOv3 dependencies in an isolated environment. No third-party model or dataset is bundled.

On Windows, the official pair filenames contain colons. Prepare a portable validation-only tree from the full official archive (also works on Linux):

```bash
python -m scripts.prepare_spair_val --archive /path/to/SPair-71k.tar.gz --output /path/to/SPair-val-portable
```

```bash
python -m scripts.pilot_spair --spair /path/to/SPair-val-portable \
  --dinov3-repo /path/to/dinov3 --weights /path/to/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --model small --size 768 --rank 20 --device cuda \
  --output runs/spair-val-small-r20.json
```

This runner selects validation only, records pair IDs, computes a normalized-black SVD reference, and compares rank-one, top-five, token-grid oracle and coordinate-trap rates. It uses discrete patch centers, **not** INSID3's official soft-argmax matcher; numerical results are not directly comparable to the published test PCK. The 216-pair validation pilot is complete; this is not the full official benchmark or a proposed method's evaluation. See [baseline results](docs/spair_pilot_2026-12-24.md). Checkpoint loading is strict and tensor-only; official ZIP checkouts can pass the verified commit via `--upstream-revision`.

## Research roadmap

1. Confirm the position-related error after a strong, matched-rank reference.
2. Separate whole-patch displacement from subpatch sampling effects; examine candidate recovery and held-out planar geometry.
3. Only if meaningful residual errors remain, fit and compare a new low-cost correction with matched rank and one-pass inference.
4. If successful, extend to additional visual backbones/tasks, Polish APIs, benchmarks and reproducible release.

Detailed design: [Pilot protocol](docs/pilot_protocol.md). Initial local verification: [2026-12-24](docs/verification_2026-12-24.md).

The core is independently written. Third-party checkpoints, datasets, upstream code and derived cached artifacts are not included. License selection is deferred until release review.
