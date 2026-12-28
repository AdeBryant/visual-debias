# Phase 12: optional direct device-side raw feature reconstruction

## API

The optional `RawFeatureArray.iter_torch_rows(device="cuda", chunk_rows=32768)` emits bounded reconstructed feature batches on a PyTorch device. Grid indices are owned CPU NumPy arrays and values are FP32 tensors, retaining raw magnitude and valid zero rows. Sparse invalid cells are omitted; INT4/8, non-64-multiple channels and close/lifetime semantics are supported. It transfers packed codes and FP16 parameters to the device **before** reconstructing. Existing CPU interfaces, file format, integrity checks and exact FP64 CPU reconstructed-search semantics are unchanged. PyTorch is lazy imported; install the existing `gpu` optional extra or use your existing compatible PyTorch environment.

```python
import torch
from visual_debias import open_feature_array
with open_feature_array("raw-store") as store:
    for batch in store.iter_torch_rows(device="cuda", chunk_rows=4096):
        # batch.coordinates = integer (y,x) positions on CPU
        features = batch.values  # torch.float32 tensor on GPU; no implicit normalization
        # Pass features directly to downstream torch processing.
```

## Profiling and frozen workload

Previously evaluated Phase 11 gallery (1,357,586 real 384D DINOv3-S tokens, four maps, 32 prior development queries). Default full verification on every store open. Windows, RTX 4080 SUPER, PyTorch 2.6.0+cu124. CPU profile shows nominal median 2.472s B32 full scan, 1.400s decode (~57%), .395s open/verify, .321s Flat add and .259s search. Contiguous slice instead of advanced indexing reduced median wall time to 2.393s (~3.2%); no separate CPU speed feature released.

GPU early direct prototype: median .701s vs decoded-CPU transfer 2.155s, with verified open included. Strong original FP16 GPU references: NPY .576s (faster) and Zarr .730s (close). Device-side INT8 allocated peak .174GB vs .109GB with host decode; not a lower-VRAM claim. PyTorch and Faiss CPU imported together caused conflicting OpenMP runtimes on this Windows environment. CPU and GPU benchmarks use independent processes rather than unsafe duplicate-runtime overrides.

## Public API validation

| Frozen profile | CPU decode + GPU upload + B32 query, median | Direct packed-to-device + B32 query, median | Reduction | Peak PyTorch allocated GPU bytes |
|---|---:|---:|---:|---:|
| INT4 | 2.581s | .696s | 73.0% | 109.4→224.1MB |
| INT8 | 2.549s | .757s | 70.3% | 109.4→224.1MB |

Three paired passes per profile, on the reused real gallery, including per-open verification, full transfer and a GPU cosine B32 query. All 32 ordered IDs matched the reconstructed Faiss reference per pass, maximum score differences 1.02e-6. Observed numerical agreement, not certified exact original retrieval or a new exact GPU search API. INT4 still fails Phase 11 original FP16 recall gate; accelerated decode does not repair quantization loss. GPU NPY can be faster; comparison only supports improved *same-code* GPU ingress plus query in this test. Additional VRAM overhead remains.

Bitwise FP32 reconstructed value/coordinate parity on CPU and CUDA for 48 synthetic dimension/precision/sparsity combinations, and on **149 prior real stores / 3,301,704 decoded rows** (both gallery bit widths plus 135 μSAM tile stores, 5 Slideflow WSI stores, 1 actual AnomalyDINO PCB1 bank). Each GPU value matched the existing CPU decoded value; this is representation/regression evidence, not a new downstream accuracy evaluation. 92 local unit tests passed (including actual NVIDIA CUDA tests). Portable hardware smoke script exercised eight synthetic sparse INT4/8 cases on RTX with bitwise equality.

## Reproduce and hardware status

Aggregate [phase12-device-rows-v1.json](benchmarks/phase12-device-rows-v1.json). The profiling scripts use the existing Phase 11 feature workspace and Phase 10 package; `verify_torch_rows_real.py` uses the candidate package sibling layout. Copy harnesses into `phase12-opt-v1` under the existing project-workspace layout. The independent portable smoke test needs no datasets, model weights or previous phases: install the current package into an existing appropriate PyTorch environment and run:

```bash
python scripts/validation_phase12/hardware_smoke.py --device cuda --output hardware-check.json
```

On any accelerator, independently verify the real device vendor/model (e.g. vendor's device management utility) and record the software stack. PyTorch's `cuda` namespace alone does not identify hardware. **No MetaX/MXMACA execution has yet been verified**; a portable torch path and NVIDIA GPU proof are not evidence of domestic hardware compatibility. Do not infer vendor acceleration from this report. Free developer-coupon pathways publicly advertised by [MetaX](https://developer.metax-tech.com/activities/6) and [campus-community program](https://www.metax-tech.com/en/ndetail/12600.html) require authenticated eligibility and actual device allocation; neither has been verified for this project. 
