# VisualDebias · 大图视觉特征引擎

**v0.6.0rc1 研究版候选 · Apache-2.0** | [英文与安装](../README.md)

VisualDebias 面向视觉基础模型输出的大图特征，解决反复保存、读取和处理海量视觉 token 时的容量和数据搬运成本问题。它接收已有模型的 H×W×C 特征，不需要重新训练大模型；位置校正为可选能力，不是通用视觉去偏或全能向量数据库。

## 核心能力

- **切片位置校正**：已知切片坐标和重叠内容，用位置场校正窄重叠特征不一致性。
- **两种压缩表示**：SpatialPQ 是单位归一化视觉嵌入；RawFeatureArray 是保留幅值的原始/稀疏特征分组 INT4/8。根据下游任务选择，不混用。
- **按需访问**：局部 ROI、有效掩码、原始坐标、Xarray/Dask、有界分块行访问和重构空间检索；可接入 PyTorch 和 Faiss。GPU 接口直接传输压缩码并解码，不需要 CPU 先还原全量特征。

## 安装与运行

```bash
git clone https://github.com/AdeBryant/visual-debias.git
cd visual-debias
python -m pip install ".[tiles,arrays]"
python examples/raw_feature_quickstart.py --arrays
```

无权重示例使用合成稀疏数据验证 ROI、掩膜、行迭代、检索及 Xarray/Dask。GPU 端以已有兼容 PyTorch 环境运行 `python examples/raw_feature_quickstart.py --torch-device cuda`；CPU torch 可用 `--torch-device cpu`。实际调用方式见[原始数组接口](raw_feature.md)、[归一化压缩接口](spatial_pq.md)、[Device 行迭代](phase12_device_rows.md)和[位置场 API](tile_api.md)。

## 已验证的实际场景和结果

| 场景 | 代表性实测 | 边界 |
|---|---|---|
| 遥感/大图 | 135.8万真实DINOv3-S特征，INT8相比FP16 Zarr节约42.38%，原始近邻 Top-10 召回98.44% | INT4召回仅70.63%；纯向量检索可选Faiss SQ8。 |
| 显微交互分割 μSAM v1.9.2（SAM1 ViT-B） | 存储减少37.12%，重构与原方案配对掩膜IoU中位数99.91% | 无界面回放、未测μSAM2；个别掩膜差异，非临床验证。 |
| 病理大切片 Slideflow | 存储相较FP16 Zarr降42.75%，原始近邻召回97.42% | 全量扫描并非更快。 |
| 工业异常检测 AnomalyDINO | PCB1独立64图，INT4特征库较FP16 Zarr减69.43%，AUROC 94.14%→94.24% | 在线检索不加速，误报与漏报变化。 |
| 千万级物理压力 | INT8 4.08GB 对 FP16 Zarr 7.08GB，分块同码排名32/32一致 | 重复与微扰构造，并非千万真实独立图像；Zarr更快、更低内存。 |
| GPU特征接入（NVIDIA） | RTX4080 SUPER，INT8 CPU先解码再上传的全流程2.549s→设备直接解码.757s，149个既有真实库逐值一致 | 显存上升，FP16 NPY在对照中更快。 |
| 国产GPU特征接入（沐曦C550） | 8组正确性测试通过；26.2万×384维合成特征，INT4 4.54倍、INT8 3.59倍加速 | 25%算力切片、同码空间、五次配对、峰值分配显存上升；非真实任务推理加速。 |

对应报告：[Phase 8](phase8_validation.md)、[Phase 10](phase10_anomalydino.md)、[Phase 11](phase11_scale.md)、[Phase 12](phase12_device_rows.md)、[沐曦 C550 实测](metax_c550_validation.md)。早期位置校正仅在特定窄重叠场景可提高匹配率，未证实通用几何配准或分割改进。保留[失败路线](third_party_probes.md)、[精确原始近邻精炼失败](phase9_exact_refinement.md)和[完整历史说明](https://github.com/AdeBryant/visual-debias/blob/668900949b100cdcd79c4574753600adad939911/docs/README_zh.md)。

**适用性判断：** 可反复读取局部特征的视觉工作流优先考虑本项目；只需要检索全局向量时，成熟的压缩向量索引可能更合适。常规量化本身非新的理论算法，重构域排序不代表原始特征完全相同。已验证真实上游软件流程，但尚无独立用户部署证明，已完成指定沐曦 C550 环境的国产 GPU 实测，但未验证所有国产硬件或项目立项。

[项目贡献方式](../CONTRIBUTING.md) · [许可证](../LICENSE) · [发布验收](release_readiness_v0.6rc1.md)
