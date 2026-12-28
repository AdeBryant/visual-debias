# VisualDebias：大图视觉特征处理与存储引擎

项目早期方向是**冻结视觉基础模型的重叠切片位置场校正**，不是通用视觉模型特征通道删除。输入采用任意编码器输出的特征图和已知的切片网格原点，在同一物理位置的重叠区域拟合共享的位置偏移量。推理时仅做一次可控向量减法及归一化，不需再次训练视觉模型，也不需追加编码器前向。


## v0.5.0 新能力：原始与稀疏特征存储后端

新增 [RawFeatureArray](raw_feature.md)：在原有归一化 SpatialPQ 之外，提供保留原始幅值的 INT4/INT8 分组编码、稀疏有效掩码与原始坐标、mmap 局部读、NumPy/Xarray/Dask 和重构特征域有界检索。真实 μSAM 与 Slideflow 的[第八阶段验证](phase8_validation.md)包含强对照和失败/不可评估情形；常规量化本身并非创新，不承诺对所有视觉模型通用或全面提速。

## v0.4.0 新能力：自适应查询和百万级多图统一检索（CPU）

基于明确的访问延迟、带宽与缓存预算合并按需读取范围，小索引或高读取成本时可走全量后缀读取；同一压缩索引内的精确排序不改变。跨场景使用全局第K分数做保守剪枝、按场景名与栅格坐标确定平分顺序，仍要扫描各场景的prefix，并非通用ANN。三幅独立约9K图像共132万真实token，实际集合相比FP16 NPY压缩12.96倍；CPU本地自适应全局检索较逐图全量精确搜索耗时减少36.8%，较逐图certified仅小幅提升。受控loopback HTTP和批量缓存测试体现不同请求开销下的资源取舍，不代表生产S3、国产GPU或外部用户已验证。[完整接口和实测](adaptive_search.md)。

## 第三方真实应用接入可行性验证（研究记录）

已运行 μSAM 原生分块缓存与交互分割流程、Slideflow 原生超大病理切片特征生成与掩膜检索流程。μSAM 空间PQ虽实现5.84～10.69倍压缩，却未满足分割掩膜保真和交互延迟门槛；Slideflow在真实65536×86016像素切片上实现原始有效区域访问收益，但原始Top10近邻召回仅约47%，而且更强的FP16 Zarr容量优势很小。第七阶段两条路线均在开发集停止、当时未启封独立测试集。第八阶段采用新的原始特征表示，独立测试结果另见验证报告；不声称上游正式采用。[完整对照及负结果](third_party_probes.md)。

## v0.3.0 新能力：可接入标准数据处理框架

SpatialPQ 将已归一化的 H×W×C 视觉特征压缩为可按空间位置读取的文件索引。安装可选依赖后可直接使用 Xarray 的标准后端和 Dask 分块计算，不必改写分类、相似度或可视化等下游任务：

```bash
python -m pip install ".[arrays]"
```
```python
import xarray as xr
with xr.open_dataset("scene_index", engine="spatialpq", chunks={"y":64,"x":64}) as ds:
    roi = ds.embedding.isel(y=slice(100,132), x=slice(100,132)).compute()
```

真实 DINOv2-S 独立遥感影像裁块的标准框架集成测试（两幅独立测试图）中，SpatialPQ 的实际储存量相对于原始FP16 NPY压缩11.69倍、相对于无损Zarr压缩10.76倍，mIoU下降0.075个百分点，预测一致率99.15%。暖缓存局部ROI查询相对该Zarr配置耗时降低40.5%，但比NPY慢，完整分类任务也比两者慢。该结果仅是受信任本地缓存的资源取舍，数据为固定2688×2688中央裁块，不能宣称全面加速或精确保留原始模型特征。读取对象明确为**有损的单位归一化特征**，不能替代SAM等模型依赖原始幅值的激活。Xarray/Dask接口测试已通过，不代表有外部用户或上游项目正式采用。[完整集成指南及实测](array_integration.md)；[压缩和检索方法](spatial_pq.md)。

## 目前已验证

10幅官方独立Massachusetts建筑航片测试，四切片低重叠布局、全目标切片检索（无已知坐标搜索限制），原始 DINOv3-B 精确匹配率1.64%，原有blank-SVD42.47%，等RMS位置均值BFD61.10%，当前图位置场65.68%，8/10图优于BFD；建筑IoU38.87%，原始38.65%，但接缝区域没有明确改善，不能宣称提升已知原点拼接/分割性能。航空场向10幅原生高分辨率自然图零标定迁移时，精确匹配51.50%对等RMS位置均值49.30%、投影44.34%、原始15.64%，见[跨域验证](tile_cross_domain_results_2026-12-25.md)。不应把此结果扩大成任意跨实例匹配、任意模型或工业部署的性能承诺。详见[确认验证](tile_confirmatory_results_2026-12-25.md)。

第二批全新10幅自然图及DINOv3-S/B双模型冻结验证已完成：S模型在3-token重叠时51.74%（等RMS均值49.06%，+2.68个百分点，8/10图获益），达到事先设定的门槛；B模型54.45%（均值53.13%）。8-token重叠时简单blank投影反而优于图校正。此结论只支持已实测的窄重叠检索场景，不外推为任意切片比例、模型家族或通用配准。详见[完整结果](cross_backbone_replication_results_2026-12-25.md)。

第三批全新10幅自然图独立冻结实验进一步验证了窄重叠标定资源方案：DINOv3-B的9裁块场在3-token重叠下精确匹配64.34%，对14裁块49.02%，10/10图获益；独立42/27编码+拟合计时4.761→1.997秒（-58.05%）。但8-token重叠下9裁块场降至23.61%，不及普通投影66.89%，不能作为通用取代方案。[完整研究结果及资源边界](calibration_resource_replication_results_2026-12-25.md)。多候选池自动检索及拒识开发门槛亦未通过，仅保留目前验证过的成对窄重叠收益。

第四批独立十图同DINOv2-S骨干与作者DVT实模型对比：graph 28.06%，DVT 23.24%，等能量均值26.35%，blank 27.70%，标准fixed-effects 28.15%。主门槛+2个百分点未达到（实际+1.71）；宽重叠下blank更好。诚实记录[完整结果](dvt_independent_results_2026-12-25.md)，不外推为通用DVT优势。

**真实使用流程**：[原生裁剪与掩膜完整CLI复现](native_crop_recipe_2026-12-25.md) 已在Windows GPU实际验证，显式指定 `--native-crop 1488 1488 --tile 768 --stride 368` 得到9裁块原点，同实验字段RMS差约2.35e−10；可选 `--valid-masks` 明确排除无效token，预检与提取完全共享几何。只推荐在已实测限制内使用，不是自动选参。

另在真实缓存的四张DINOv3特征切片上，用三轮独立进程比较相同格式的NPY写出，峰值内存337.07→119.82MiB（−64.45%），全部特征与覆盖掩膜完全相同。此计时不包括编码/标定，详见[实测报告](real_mosaic_resource_2026-12-25.md)。[金种子技术与工程证据、缺口](seed_readiness_2026-12-25.md)。

## CPU核心演示
```bash
python -m pip install -e ".[tiles]"
python -m visual_debias.tile_demo
visual-debias --help
```

## 实际用法
1. 先检查标定布局：`visual-debias plan-grid --manifest geometry.json --output plan.json --require-connected`。也可用DINOv3适配器 `--plan-only` 在不加载权重的情况下检查真实影像尺寸/网格。四张仅有3-token重叠的角部切片有2,025个连通分量，不能独立拟合全局位置场；可以应用已有标定场。详见[几何预检](tile_api.md#plan-calibration-geometry-before-encoding)。
2. 用已有编码器提取固定大小的重叠特征切片。可用自带DINOv3适配器（模型源码、权重需自行合法获取和保存，项目不打包）。
3. 准备标定图清单：scene_id、canvas_shape、tile_shape、encoder_id、切片原点（均为token网格，以行、列顺序）及本地`.npy`特征文件。可附整个场景的布尔有效区域。
4. 标定 `visual-debias calibrate --manifest calibration.json --output position-field.npz`。
5. 对独立场景审计 `visual-debias audit --manifest independent.json --field position-field.npz --retrieval-queries 32 --output audit.json`。
6. 校正单切片用 `apply`，校正并聚合完整大图用 `stitch`。输出包含显式有效覆盖mask；不填补空缺。 `--strength` 从0至1，0为归一化原始特征，1为全校正。

具体清单格式及Python API见[英文主页/API](../README.md)和[API说明](tile_api.md)。本项目自有源代码采用[Apache-2.0许可证](../LICENSE)。第三方模型、权重与数据仍遵守各自原有许可，不随项目发布。欢迎按[贡献指南](../CONTRIBUTING.md)提交可复现的问题和改进。不能在相同标定场景上把一致性改善当成独立验证。

[固定源快照验收与安装复现](release_candidate_acceptance_2026-12-26.md) · v0.1.0 source candidate verified 2026-12-26.

