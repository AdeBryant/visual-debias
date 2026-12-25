# VisualDebias v0.1.0：候选版本验收与使用说明（2026-12-26）

**状态：可安装的研究型源代码候选（Research release candidate），不是正式商业发行版，也不是已获批的种子计划。** 本次验收锁定源代码 [9f2933cf17e9dfdb3768909d2c5d8c1d49ec37d5](https://github.com/AdeBryant/visual-debias/commit/9f2933cf17e9dfdb3768909d2c5d8c1d49ec37d5)。[源代码 ZIP](https://github.com/AdeBryant/visual-debias/archive/9f2933cf17e9dfdb3768909d2c5d8c1d49ec37d5.zip)。没有创建 GitHub Release/tag，也没有发布 PyPI 包；以下固定提交或从源码安装，不要用同名未知 PyPI 包。第三方权重、影像、标签和特征未随源码分发。

## 1. 使用者可以做什么

对同一视觉基础模型、同一预处理、同一 token 网格尺寸的大图重叠切片，利用已知切片原点与相同物理位置的重叠特征：

1. **Plan**：只用几何与有效区 mask 检查标定图连通性；不需要模型、权重、标签或特征。
2. **Calibrate**：在独立标定场景估计加性位置偏置场，保存可追溯元数据与连通分量信息。
3. **Audit / Apply**：在不同场景诊断重叠处特征一致性和匹配表现，可设置校正强度 0–1。可使用 NumPy 或可选 PyTorch GPU 驻留校正。
4. **Stitch**：由指定原点聚合修正后的特征，显式输出有效覆盖区；条带模式减少整图工作内存。

典型使用者是已经有切片特征和可靠空间坐标的遥感、工业大图、显微图像或通用高分辨率视觉系统的研发人员。仅航空和自然图像特征实验已经完成，其他场景是待验证的潜在应用，不是已有部署。该工具不能从未知位姿自动进行可靠配准，不能保证提升分割或分类。

## 2. 最短复现路径

建议 Python 3.10–3.12 的独立环境，Git 和 NumPy；拟合需 SciPy。以下从固定快照运行，全流程不下载模型或数据。请为每次运行指定新的输出目录。

```bash
git clone https://github.com/AdeBryant/visual-debias.git
cd visual-debias
git checkout --detach 9f2933cf17e9dfdb3768909d2c5d8c1d49ec37d5
python -m pip install ".[tiles]"
python -m unittest discover -s tests -v
python -m scripts.create_demo_tiles --output demo_tiles
visual-debias calibrate --manifest demo_tiles/calibration.json --output demo_tiles/field.npz
visual-debias audit --manifest demo_tiles/independent.json --field demo_tiles/field.npz --retrieval-queries 8 --output demo_tiles/audit.json
visual-debias stitch --manifest demo_tiles/independent.json --field demo_tiles/field.npz --taper --output demo_tiles/dense.npz
visual-debias stitch --manifest demo_tiles/independent.json --field demo_tiles/field.npz --taper --stripe-rows 16 --output demo_tiles/striped
```

这是一套已知真值的合成示例，并不是实际图像准确率。真实特征输入和 DINOv3 原生尺度标定见 [API](tile_api.md) 与 [真实 CLI 复现](native_crop_recipe_2026-12-25.md)。建议先在独立样本验证 raw、matched-mean、field、blank 等对照，并确保同模型、同预处理和标定/评估场景隔离。默认不自动选择强度、投影或标定布局。

## 3. 固定源快照的最终交付验收

独立 Linux/Python 3.12.16，匿名 Git clone（credential helper 禁用），源提交核验一致；独立 venv 复用系统已安装 NumPy 2.3.5 / SciPy 1.17.0 / setuptools 84.2.1，离线构建 wheel、安装 wheel，再从源码目录之外调用 **已安装 CLI**。不将复用的系统依赖说成重新联网安装的全新依赖环境。

| 检查 | 实测 |
|---|---|
| 测试 | 56项，55通过、1项可选 PyTorch 缺失跳过；此前 Windows/PyTorch 本地56/56 |
| wheel | visual_debias-0.1.0-py3-none-any.whl；合法 SPDX Apache-2.0，LICENSE 按包安装，Python >=3.10 |
| wheel SHA-256（此次构建，不是跨机器可重现哈希承诺） | `911e4f393355d51611967863bc8020b8d63a153bb0477870824f28c289f28f38` |
| 安装后 CLI 独立运行 | calibrate、audit、dense/striped stitch 均成功；380个合成双向查询 exact 56.32%→100.00%，cosine drift 0.313725→9.05e-17 |
| 合成密集/条带结果一致性 | feature max abs diff=0；valid mask 完全一致 |
| 最新相关跨平台 CI | [51783835686](https://github.com/AdeBryant/visual-debias/actions/runs/51783835686) 与 [51784261863](https://github.com/AdeBryant/visual-debias/actions/runs/51784261863) 各 Windows/Ubuntu × Python3.10/3.12 四组全部成功；锁定快照较后者仅文档及汇总 JSON 更新 |
| 实际资源与模型 | [真实 B9 标定](native_crop_recipe_2026-12-25.md)；[真实缓存条带](real_mosaic_resource_2026-12-25.md)；GPU对比见各实验报告 |

## 4. 技术成果与边界

- DINOv3-B 10幅独立航空数据窄重叠检索：65.68% vs 同RMS均值61.10%，+4.59 pp。
- 独立自然图像的固定9裁块布局：64.34% vs 14裁块49.02%；实际编码+拟合耗时4.761→1.997秒（−58.05%）；几何布局、数量和幅度共变。不能推广为所有重叠布局：宽重叠性能明显恶化。
- 真实四切片缓存的相同格式 NPY 聚合：Windows进程峰值工作集337.07→119.82 MiB（−64.45%），三次输出完全一致；不含模型编码或标定。
- 作者真实 DVT 对照：图偏置场28.06%、DVT23.24%、同RMS均值26.35%、标准固定效应28.15%；预设超过均值2 pp的主门槛没有通过。真实分割、盲配准和大图库拒识亦未验证出可靠提升。不能称为全场景新SOTA或普适去偏。

证据的完整索引与评审维度对照：[种子项目证据](seed_readiness_2026-12-25.md)，以及 [ROADMAP](../ROADMAP.md)、[CHANGELOG](../CHANGELOG.md)。

## 5. 后续维护与兼容性计划

- 保持核心数据格式、模型身份校验、mask 和坐标语义；每次变更持续跑无权重跨平台 CI；新增可复现问题时以独立场景核验原始基线、等能量对照和输出有效区。
- 真实用户反馈/issue 可形成面向更广视觉流程的适配任务；目前没有外部采用的证据。
- 国产算力路线：先验证设备供应商支持的 PyTorch 版本及 NumPy 预处理，确认 field 应用、归一化和显存数据类型，随后验证真实 DINOv3 编码适配、CPU/设备一致性、同一输入的耗时与峰值显存。无专有 CUDA 内核是便于尝试迁移的条件，**不是**已测 MXMACA 或其他国产卡支持。设备、软件版本和实际结果须在取得授权环境后记录。
- 申报材料可据以上成果凝练为“面向视觉基础模型大图切片的一致性诊断、可控标定与低内存聚合组件”。优先考虑视觉 AI Infra 方向；正式征集未发布，年度资格、团队和国产生态要求届时逐项核实。不要将候选工程成熟度等同于已达到重点立项评审标准。

本阶段技术工具、适用边界、实测证据和可复现流程已交付。下一阶段的外部复现/适配和社区影响需要真实环境与使用者，不应靠追加同一测试集的调参或无证据宣传代替。
