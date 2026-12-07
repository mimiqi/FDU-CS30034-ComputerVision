# RealSR 实验写作素材入口

合作者请先读[实验故事线与写作导引](../../../docs/实验故事线与写作导引.md)，再按下表取用素材。导引交代了路线选择、研究问题、两类表格的作用、实验结论、图注及参数依据；本目录整理对应主表素材，消融材料继续引用已有目录。

## 表格与实验依据

| 用途 | 素材 | 读取说明 |
| --- | --- | --- |
| 跨方法主表 | [benchmark.csv](tables/benchmark.csv) | 仅 Bicubic、EDSR、IMDN、SwinIR-light、HAT-L；初始化、更新次数及重复类型保留 |
| 主表逐图核对 | [benchmark_per_image.csv](tables/benchmark_per_image.csv) · [训练明细](tables/benchmark_training_repeats.csv) | 500 行逐图均值；Bicubic 加 8 次训练的 9 项成绩记录 |
| 五条件消融 | [原始结果 CSV](../realsr_v3_x2_swin_hat_20261205/materials/tables/main_results.csv) · [种子配对效应](../realsr_v3_x2_swin_hat_20261205/materials/tables/seed_paired_effects.csv) | 历史文件名 main_results 是链内消融；含 val/test 与 Bicubic，按用途筛选 |
| 训练曲线 | [PNG](../realsr_v3_x2_swin_hat_20261205/materials/figures/training_curves.png) · [PDF](../realsr_v3_x2_swin_hat_20261205/materials/figures/training_curves.pdf) | 15 组共同 60k 配方的训练和验证过程 |
| 稳定性 | [配对效应图](../realsr_v3_x2_swin_hat_20261205/materials/figures/paired_effects.png) · [逐图效应](../realsr_v3_x2_swin_hat_20261205/materials/tables/image_paired_effects.csv) | 三个训练种子与逐图描述分别解释 |
| 区域与成本 | [图](../realsr_v3_x2_swin_hat_20261205/materials/figures/regional_and_cost.png) · [区域 CSV](../realsr_v3_x2_swin_hat_20261205/materials/tables/regional_paired_effects.csv) · [成本 CSV](../realsr_v3_x2_swin_hat_20261205/materials/tables/inference_cost.csv) | 验证区域、同 A40 前向成本，支持取舍 |
| 参数与 60k 解释 | [依据表](tables/parameter_choices.csv) · [作者配置](metadata/author_HAT_x2_config.yml) · [预算曲线](../realsr_v3_x2_swin_hat_20261205/materials/figures/budget_sensitivity.png) | 最初预算理由与事后曲线检查分开说明 |
| 指标与来源 | [协议](metadata/metric_protocol.json) · [主表来源](metadata/benchmark_sources.json) · [素材指纹](copied_assets.json) | 路径仅记录原 HPC 来源；阅读表格、图片不需要该环境 |
| 写作核对 | [论点与证据](tables/story_evidence.csv) · [简要验收预览](../../../docs/简要验收报告_2026-12-07.pdf) | 用于组织正文、检查论断及范围 |

## 主表对应的图像

以下四个测试 ID 来自前期训练前预定清单，全部保留。图像使用主表方法相同配置的 seed42 输出，包含 LR、Bicubic、EDSR、IMDN、SwinIR-light、HAT-L、HR 的整体与相同位置局部。整图指标取自原浮点评测，展示 PNG 已量化。裁块在整理阶段依据 HR 梯度选择，详见[选择与来源记录](metadata/benchmark_cases.json)。

- [Canon 008](cases/benchmark/Canon_008_benchmark.png)
- [Canon 041](cases/benchmark/Canon_041_benchmark.png)
- [Nikon 002](cases/benchmark/Nikon_002_benchmark.png)
- [Nikon 048](cases/benchmark/Nikon_048_benchmark.png)

消融使用[原材料浏览页](../realsr_v3_x2_swin_hat_20261205/materials/index.html)中的 10 个既定场景，另有明确标为事后选择的验证失败案例。该旧页面中“主表”的称呼对应链内消融，正式报告按上表分类使用。

## 素材范围

本目录是原仓库内的写作素材，不需要解压 ZIP。12 个复制资产与核对指纹登记在 copied_assets.json，原始消融材料保留原位。完整训练代码、历史运行记录和权重来源可通过导引中的实验链接继续追溯；数据集与模型权重由实验端保存。此入口与导引随交付分支发布；[源码与推理说明](../../../reproduction/README.md)登记 Git 标签和权重的使用方法。

23 个相关运行的配置、损失日志和 val/test 逐图记录见 [records/](records/)，权重与来源见[登记表](metadata/run_registry.json)。[核查记录](metadata/repository_verification.json)在交付前生成。
