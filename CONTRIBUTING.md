# Contributing to VisualDebias

Thank you for helping improve the reliability and practical storage/access of large visual foundation-model feature grids.

## Reproduce before changing
- Install from source with `python -m pip install -e ".[tiles]"`.
- Run `python -m unittest discover -s tests -v`, `python -m visual_debias.tile_demo` and `python examples/raw_feature_quickstart.py`. For array changes add `--arrays` with `.[arrays]`; for device changes run `--torch-device cpu` and on the actual accelerator where available.
- For performance claims, report encoder/checkpoint identity, preprocessing, tile size/stride, device, and scene-disjoint calibration/evaluation. Include raw features and a matched-strength position-mean control; report failures as well as gains. Do not tune on a locked test set.
- New adapters should preserve explicit coverage masks, identity checks, connected-component reporting and strength=0 behavior. Raw and normalized feature representations must remain explicit; assess actual archive bytes, downstream fidelity, memory and strongest appropriate baselines. Do not claim accelerator support without actual hardware verification.

## Issues and pull requests
For bugs, provide a minimal synthetic reproduction, expected and actual behavior, and version/environment details. Do not attach private imagery, proprietary model weights, credentials, or raw personal data. For a new application, describe the intended task, assumptions and independent evaluation protocol. For patches, include focused tests and explain compatibility implications. Contributions of original code are under Apache-2.0; identify any third-party dependencies and their licenses before proposing inclusion.

## Scope
VisualDebias supports optional calibrated position fields for aligned overlapping feature tiles, separate lossy normalized and raw/sparse feature stores, and bounded CPU/device integration. It does not promise original-feature exactness, universal performance improvement, arbitrary registration or clinical correctness. Benchmark data and upstream model assets must be obtained under their own terms.

## 中文
欢迎提交最小可复现示例、独立验证结果、模型适配器及性能改进。请勿上传未获授权的影像、标签、模型权重或个人数据。新增方法请提供公平对照、失败案例和测试。自有贡献采用 Apache-2.0，第三方资源保留其原许可。
