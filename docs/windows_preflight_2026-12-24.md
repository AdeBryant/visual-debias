# Windows GPU preflight (2026-12-24)

- NVIDIA RTX 4080 SUPER (16 GB), PyTorch 2.3.1 / CUDA 12.1; CUDA matrix smoke passed.
- Official DINOv3 public source archive, commit `6876159a11b4df116f30f667f8c9888617df0751` (ZIP comment); SHA-256 `9b8e9736e97f0557f24d2cd974ee667d6fe6a1420bd640bc9048f17168646e1c`. ZIP CRC and paths verified.
- User-provided local ViT-S/16 LVD-1689M checkpoint (86,531,063 B); file SHA-256 `08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d`. Strict tensor-only loading matched every key. Official model forward at 256 yielded finite fp32 (1,384,16,16) features. Windows PyTorch reports no flash attention; normal SDPA fallback worked, no environment changes.
- The official SPair archive has colon-containing pair JSON filenames; Windows uses colons for alternate data streams. Portable preparation preserves original manifest IDs, encodes annotation filename colon, uses only validation metadata and validation-referenced JPEG images, and rejects duplicate/out-of-scope paths.
- 10 unit tests passed on Windows, including a fictional archive test. At 768 resolution, rank 20, the complete matching pipeline ran on two artificial shifted shapes and correctly predicted both toy queries in both arms. **Synthetic fixture only, not real benchmark performance or evidence of a benefit.**
- Real official SPair data transfer in progress. No official validation or test metrics yet; neither checkpoint nor data is distributed in this repository.
