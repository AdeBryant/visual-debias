# MetaX C550 · direct packed-row ingestion validation (2026-12-29)

**Result:** the unmodified v0.6.0rc1 raw-row API runs on one actual MetaX C550 fractional device. Eight synthetic correctness configurations and two larger synthetic dense workloads passed exact reconstruction comparisons. Device-side decoding shortened warm local feature ingestion relative to CPU decoding followed by transfer on this same device. This is **not** a real downstream model benchmark or a cross-vendor speed comparison.

## Environment and provenance

- Tested package source: [pinned commit d84055985e43672c12b8bf3765c8d4b505c9a31f](https://github.com/AdeBryant/visual-debias/tree/d84055985e43672c12b8bf3765c8d4b505c9a31f). A pure Python wheel was built from that checkout before delivery: 75,684 bytes, SHA-256 `4f352a04c5fa13a1a7915f470bbfa7e03650985ab7760bcd71adebb563d97952`. This identifies the observed build, not a deterministic-build guarantee.
- Separately rented Linux cloud container (x86-64, kernel 5.15.0-119-generic), MetaX C550 reported by both `mx-smi` and PyTorch. The physical board reports 65,536 MiB, but the allotted **sGPU slice has 25% compute and 16,000 MiB memory quota**. This is not an unrestricted full card.
- Actual runtime: MX-SMI / kernel driver 3.100.1, MACA 3.10.2.6, torch 2.10.0+metax3.10.2.6, Python 3.12.11, NumPy 1.26.4. Torch exposed its CUDA-compatible API (runtime attribute 11.6) and device name MetaX C550. The name of the API is not hardware evidence by itself.
- The package was installed from the wheel with `--no-deps --target` into a separate directory; vendor PyTorch was not upgraded. No model weights or external datasets were downloaded. The owner ran the supplied offline package in the rental via SSH.
- Raw returned result archive passed ZIP CRC testing (3,776 bytes, SHA-256 `2d264e1d4290426a7299cfff81614c01cd44ffde1faa463b5b7be1b775accafa`). The two unedited result JSON records are available below; private access and instance identifiers are not published.

## Correctness

[Portable smoke](../scripts/validation_phase12/hardware_smoke.py): fixed seed, grids of 77×83, random invalid-cell mask, one valid all-zero vector, INT4/INT8 × 63/64/129/384 channels, batch size 527 and non-divisible tails. All 8 cases (40,882 valid rows total) passed `np.array_equal` for CPU reconstructed coordinates/values versus GPU reconstructed coordinates/values and checked actual tensor device type and float32 dtype. This is exact numerical elementwise agreement on the **same compressed representation** (not raw prequantized features or a signed-zero bit-pattern audit). [Machine-readable smoke results](evidence/metax_c550_20261229/hardware-check.json).

## Warm local ingestion performance

[Benchmark script](../scripts/validation_metax/benchmark_metax.py): deterministic synthetic dense 512×512×384 standard-normal array (262,144 rows), one valid zero vector, one immutable store per bit width. Input has no model or task semantics. All reconstructed coordinates/values matched the CPU reference over the whole store for each bit width before timing. Fixed 32,768 rows per chunk. CPU path = CPU decode using public row API then transfer float32 to GPU. Device path = transfer packed codes and quantizer parameters then decode on GPU using public torch row API. Both open/consume/close the same store, synchronize each batch, warm up both paths, and alternate execution order across five paired repetitions. Warm local storage; timing is end-to-end **row ingestion**, not final inference, retrieval latency or training speed.

| Precision | CPU decode→upload median (s) | Device decode median (s) | Speedup | Time reduction | Actual store bytes |
|---|---:|---:|---:|---:|---:|
| INT4 | 0.59625 | 0.13144 | 4.54× | 77.96% | 56,624,111 |
| INT8 | 0.52715 | 0.14691 | 3.59× | 72.13% | 106,955,760 |

All five repetitions completed for each mode/precision; min–max ranges INT4 CPU 0.57383–0.61552 s / device 0.12786–0.13265 s; INT8 CPU 0.52114–0.56503 s / device 0.14407–0.14779 s. In both bit widths, Torch peak allocated memory rose from 96.0 MiB (CPU decode→upload) to 157.5 MiB (device decode), while Torch peak reserved remained 178 MiB, after a warm-up. These allocator figures do not measure total device memory use. [Machine-readable timings](evidence/metax_c550_20261229/benchmark.json).

## Reproduction on an already available vendor environment

Use the exact tested package source with a compatible vendor PyTorch installation, Python ≥3.10 and NumPy ≥1.24. Do not overwrite adapted PyTorch with a generic GPU wheel. From a source checkout at the tested commit, build a wheel without upgrading the vendor stack; use `--no-deps` and an isolated package target if appropriate. From this evidence revision, run the unmodified smoke and benchmark scripts in that environment:

```bash
mkdir -p metax-results
mx-smi
python scripts/validation_phase12/hardware_smoke.py --device cuda --output metax-results/hardware-check.json
python scripts/validation_metax/benchmark_metax.py --output metax-results/benchmark.json
```

The actual offline runner is [run_offline.sh](../scripts/validation_metax/run_offline.sh), designed for a directory containing the wheel, the two Python scripts and vendor runtime. It records the environment and bundles the result files. No external dataset or weights are required.

## What this adds / what remains unknown

- Actual domestic-device feasibility has been demonstrated for this exact C550 slice and software stack, with no changes to the existing raw feature API. This is useful ecosystem evidence for an AI infrastructure application.
- This is one rented C550 slice, not C500, full-card throughput, multi-GPU scaling, universal MetaX/MACA version support, an independent adopter, or a production deployment. The earlier [NVIDIA Phase 12](phase12_device_rows.md) timings use a different, real-data workflow and must not be compared as a GPU-vendor speed contest.
- CPU/GPU equality is in the decoded common code space, not preservation of all original FP32 values or ground-truth accuracy. No downstream model quality was measured here; prior real application results remain separate.

## 中文摘要

在实际沐曦曦云 C550（sGPU 25% 算力、16,000 MiB 显存配额）及适配版 PyTorch 2.10.0+metax3.10.2.6 上，原有 API 无需修改即完成 8 组 INT4/INT8 稀疏特征重构正确性测试（共 40,882 行，逐元素及坐标一致），并对 26.2 万行、384 维合成特征完成同码空间的全量一致性与五次配对接入计时。设备直接解码相较 CPU 先解码再上传，INT4 中位耗时 0.596→0.131 秒（4.54 倍），INT8 0.527→0.147 秒（3.59 倍）。PyTorch 峰值分配显存由 96 MiB 增至 157.5 MiB。此结果验证真实国产 GPU 的指定环境兼容性与合成数据接入效率，不代表真实任务端到端加速、整卡性能或所有国产 GPU 兼容。
