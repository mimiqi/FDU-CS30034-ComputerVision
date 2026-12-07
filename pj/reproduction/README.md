# 源码版本与推理复核

交付使用 Git 保存实验源码版本。当前 `sr` 与 `sr_lineage` 的组合指纹等于正式 SwinIR→HAT 训练时指纹；早期两批的源码通过独立 Git 标签保留。源码指纹由 Python 相对路径及原始字节计算，与 Git 提交号是不同的标识。

| 源码标签 | 对应实验 | 校验范围 |
| --- | --- | --- |
| `realsr-source-20261207` | 五条件三种子主线；HAT-L 模型核心 | `sr + sr_lineage`；HAT-L 为 `sr` |
| `realsr-source-joint-20261204` | 小型 EDSR、IMDN 联合训练 | `sr + sr_refine` |
| `realsr-source-swinir-light-20261202` | 主表 SwinIR-light | `sr` |
| `realsr-source-hat-execution-20261203` | HAT-L 实际多卡训练入口 | `sr_parallel` |

精确值见[source_versions.json](source_versions.json)。归档标签保存冻结时的源文件，未重复打包多份源码。需要查看历史实现时，可执行 `git show <标签>:pj/sr/model.py` 或用 `git archive` 导出；无需切换当前工作目录。

## 推理

在 `pj/` 下执行：

```bash
python evaluation/infer_registered.py --list
python evaluation/infer_registered.py --run cab_w16_seed42 --smoke
python evaluation/infer_registered.py --run cab_w16_seed42 \
  --checkpoint /path/to/best.pt --input /path/to/LR.png \
  --output /path/to/new_SR.png --device cpu
```

`--smoke` 使用已登记权重做 16×16 CPU 输出维度和有限值检查，不计算 benchmark。完整推理要求 RGB 输入和新的 PNG 输出路径。使用 CUDA 时，先核验已分配空闲卡，并显式设置 `CUDA_VISIBLE_DEVICES`。

入口从[23 个运行的登记表](../evaluation/reported/realsr_v3_x2_handoff_20261207/metadata/run_registry.json)选择配置和权重，校验 SHA256、参数量、选点和数据清单指纹。若当前源码指纹与该运行不同，会从已登记的 Git 标签临时导出精确源码、核对指纹，再严格加载权重；不会修改当前代码。请保留 `.git` 并执行 `git fetch --tags`。权重本地化后使用 `--checkpoint` 覆盖原 HPC 路径。

## 训练与结果来源

[运行记录](../evaluation/reported/realsr_v3_x2_handoff_20261207/records)保留 23 个相关运行的配置、训练损失、验证成绩及验证/测试逐图表；对应仓库路径已写入登记表。所有最佳权重由验证 RGB PSNR 选择。实际训练环境见[版本记录](../evaluation/reported/realsr_v3_x2_handoff_20261207/metadata/environment.json)，requirements.txt 是建议版本范围。

`sr/train.py` 是基础训练入口，`sr_refine/` 和 `sr_lineage/` 分别对应早期改动及改进链对照，`sr_parallel/` 保留 HAT-L 多卡执行实现。历史运行计划保留原 HPC 路径，作为实验来源记录；迁移或新训练需要另建数据清单、计划与输出目录，保持配置、源码、初始权重和独立优化器可追溯。登记表中的 parent 字段区分未训练模板与官方预训练起点。

所有报告指标来自原始 RGB 浮点预测；展示 PNG 已量化。源码标签及 CPU 短测用于核对接口和来源，不代表本次重新进行完整训练或 GPU 评测。

HAT-L 的单卡到双卡迁移、全局 batch8 与随机数策略保留在[迁移记录](../evaluation/reported/realsr_v3_x2_handoff_20261207/records/hat_l/migration.json)及[多卡执行记录](../evaluation/reported/realsr_v3_x2_handoff_20261207/records/hat_l/parallel_execution.json)。改变 world size 会改变随机训练轨迹，主表将其记为一次训练运行；多卡入口的源码指纹与模型核心分别登记。
