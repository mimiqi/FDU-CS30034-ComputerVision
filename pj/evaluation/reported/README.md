# 当前实验交付

请先阅读[写作素材索引](realsr_v3_x2_handoff_20261207/README.md)和[实验故事线](../../docs/实验故事线与写作导引.md)。跨方法主表与 SwinIR→HAT 消融分别组织。下方为最早已发布基线的历史记录。

# RealSR V3 ×2 实测记录

任务是把相机照片的宽、高各放大两倍，并用同一场景的高清照片评分。这批实验的编号是 `realsr_v3_x2_seed42`。从官方训练集划出 365 对用于训练、41 对用于验证，官方测试集包含 100 对照片。模型在验证集上选择权重，测试集用于报告最终成绩。

## 核对数据划分

[数据划分表](realsr_v3_x2_seed42/split.csv)列出全部 506 对照片。每个 `id` 唯一对应一对低清、高清照片，`official_split` 是数据集原有分组，`split` 是本次实验实际用途，`group` 是划分时采用的场景组标识。对照末列即可找到每张照片属于训练、验证还是测试。

在另一台机器重建时，保留解压后的目录层级，让 `--data-root` 指向包含 `RealSR(V3)` 的目录，使用项目的 `sr.prepare`、`--seed 42` 和 `--val-fraction 0.1` 生成当地的清单。将新清单的 `samples` 与上表按 `id` 匹配，每个 ID 都应该恰好出现一次，且 `camera`、`official_split`、`group`、`split` 四列逐项相同。Canon 的训练、验证、测试分别有 180、20、50 对，Nikon 分别有 185、21、50 对。本机数据目录写在原始 JSON 里，异地重建后整份 JSON 的文件指纹可能不同。发表的两张测试逐图表中的 100 个 ID 均可在本表的 `test` 行找到。

## 已完成的测试

| 方法 | 测试照片数 | RGB PSNR（dB） | RGB SSIM |
| --- | ---: | ---: | ---: |
| 双三次插值放大（`bicubic`） | 100 | 30.0198 | 0.86543 |
| EDSR 基线（`base`，20,000 步） | 100 | 31.8428 | 0.89940 |

两项指标越高，代表放大结果在对应指标下越接近高清照片。基线的平均 PSNR 提高了 1.8231 dB，SSIM 提高了 0.03397。按同一照片 ID 配对，基线在 100 张中的 97 张上提高了 PSNR。测试时保留完整边缘，以 RGB 浮点图计算每张的分数，再对 100 张取算术平均。

- 双三次插值的运行环境、评分细节和逐张成绩见[结果汇总](realsr_v3_x2_seed42/bicubic/summary.json)和[逐图表](realsr_v3_x2_seed42/bicubic/per_image.csv)。
- 基线的配置、权重指纹和逐张成绩见[结果汇总](realsr_v3_x2_seed42/base/summary.json)和[逐图表](realsr_v3_x2_seed42/base/per_image.csv)。

## 暂停时的进度

本地实验于 2026 年 11 月 24 日 21:10（北京时间）暂停。基线已完成 20,000 步。原版空间融合模型（`spatial`）的最后一条训练记录是第 2,400 步，最近一次保存权重和验证是在第 2,000 步。此时在同一批 41 张验证图上，基线为 30.8800 dB，空间融合为 30.7979 dB。这两次早期验证只能描述训练初期的表现。空间融合的最终测试成绩待测，固定平均融合（`mean`）和整图共享权重（`global`）尚未开训。

- 基线的 200 个训练记录点和 20 个验证记录点见[训练曲线数据](realsr_v3_x2_seed42/base/train.csv)和[验证曲线数据](realsr_v3_x2_seed42/base/validation.csv)。
- 空间融合的 24 个训练记录点和 2 个验证记录点见[训练曲线数据](realsr_v3_x2_seed42/spatial/train.csv)和[验证曲线数据](realsr_v3_x2_seed42/spatial/validation.csv)。

## 记录出处

本目录保留当次运行导出的原始 CSV 和 JSON。原始测试表保存在 `evaluation/results/realsr_v3_x2_seed42/<方法>/`，训练和验证记录保存在 `evaluation/runs/realsr_v3_x2_seed42/<方法>/`，暂停时间来自 `evaluation/logs/realsr_job.stop.json`。两份测试汇总的 `manifest_sha256` 均为 `8b7c845ba3f1dec100978bffe704d0c0a516d056356234d8f32708c7c08e1321`，对应同一份数据清单。逐图表的 `id` 是相对于数据集的照片标识，可用于在两张表之间核对同一张图。
