# RealSR V3 ×2 实验与写作素材

本项目完成真实配对 RGB ×2 超分辨率实验，为课程报告提供可核对的代码、结果和分析素材。报告主线沿 SwinIR→HAT 的窗口、CAB、OCAB 改进思路，在共同未训练起点、三种子和统一 60k 预算下拆解各项收益，再结合区域误差、图像细节和推理成本作选择。

**合作者请先读[实验故事线与写作导引](docs/实验故事线与写作导引.md)，再进入[表格与图像素材索引](evaluation/reported/realsr_v3_x2_handoff_20261207/README.md)。**

## 主要结果

跨方法主表以 Bicubic 为基线，保留 Bicubic、小型 EDSR、IMDN、SwinIR-light、HAT-L 五项。初始化、训练预算和规模随成绩列出，作用是交代代表方法的实测表现。SwinIR→HAT 五条件另列消融。

链内 CAB 相对 W16 的测试 PSNR 三种子均值提高约 0.1262 dB，三个种子同向，100 张测试图中 88 张的种子平均效应为正。OCAB-only 未得到稳定改善，完整 HAT 的 PSNR 低于 CAB-only，SSIM 均值略高。本轮将 CAB-only 作为质量与成本取舍的优先候选，结论限定在当前数据划分和训练配方；固定宽深后的参数量不同。

## 阅读与复核

- [作业原始要求](任务目标.md)：任务、数据和评分项。
- [故事线与写作导引](docs/实验故事线与写作导引.md)：动机、研究问题、章节顺序、论点与证据、参数依据和结论范围。
- [写作素材索引](evaluation/reported/realsr_v3_x2_handoff_20261207/README.md)：主表、消融、逐图成绩、训练曲线、整体及局部图、失败例和成本。
- [源码版本与推理说明](reproduction/README.md)：Git 标签、源码指纹、权重来源及推理命令。
- [内部简要验收预览](docs/简要验收报告_2026-12-07.pdf)：辅助理解实验逻辑。

## 数据与评测

RealSR V3 ×2 共 506 对，划分为 365 训练、41 验证、100 测试，保留官方测试集。验证 RGB PSNR 选最佳权重，测试集用于最终结果。整图浮点评分，不额外裁边、不先量化、不使用自集成。详见[指标协议](evaluation/reported/realsr_v3_x2_handoff_20261207/metadata/metric_protocol.json)与[数据来源](https://github.com/csjcai/RealSR)。

## 运行入口

克隆交付分支并获取源码标签：

```bash
git clone --branch handoff/realsr-x2-experiments https://github.com/chenlx2022/FDU-CS30034-ComputerVision.git
cd FDU-CS30034-ComputerVision
git fetch --tags
cd pj
python -m pip install -r requirements.txt
python evaluation/infer_registered.py --list
```

使用已登记的权重进行推理：

```bash
python evaluation/infer_registered.py --run cab_w16_seed42 \
  --checkpoint /path/to/best.pt --input /path/to/LR.png \
  --output /path/to/new_SR.png --device cpu
```

数据集与大权重留在实验端，仓库登记原位置和 SHA256；合作者获取权重后可用 `--checkpoint` 指定本地位置。图片、表格和写作导引可直接在仓库阅读。实验代码包含其他探索方法，正文与主表按导引中的研究问题组织。
