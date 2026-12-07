# SwinIR 到 HAT 受控实验

五条件 × 三训练种子的 15 组均已完成 60k 训练、41 图验证和 100 图测试。主表与消融的分类、具体结论和图注见[故事线与写作导引](../../../docs/实验故事线与写作导引.md)。

- [材料浏览页](materials/index.html)：冻结的表格、训练曲线、区域诊断、案例与成本。
- [消融结果](materials/tables/main_results.csv)：历史文件名 main_results，含 val/test 及 Bicubic 行，报告中作为链内消融。
- [种子配对效应](materials/tables/seed_paired_effects.csv)和[逐图效应](materials/tables/image_paired_effects.csv)。
- [共同初始化及原版前向对齐核查](checks/cpu_equivalence.json)。
- [正式实验条件](materials/experiment_conditions.json)和[训练计划](plan.json)。
- [完整运行记录](../realsr_v3_x2_handoff_20261207/records)：与代表方法结果一同登记。

原材料浏览页内“主表”沿用历史名称，对应这里的机制消融；跨方法主表请用[交付索引](../realsr_v3_x2_handoff_20261207/README.md)。
