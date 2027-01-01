# PatchLens · DINOv2 少样本外观异常检测

**同一个零件，换了光照，模型还能分清阴影和污渍吗？**

用 5 张正常零件图建立局部特征库，另用 12 张正常图校准报警阈值。冻结 DINOv2 ViT-S/14，无需用缺陷样本训练。支持批量检测、缺陷热力图、整图与局部特征对照，以及侧光压力测试。

![缺口、正常件、划痕和污渍的检测结果](docs/base/gallery.png)

从左到右为输入、标注、局部异常距离、叠加图和判定。白色标注只用于评测。暖色表示该区域与正常参考特征的距离较大。

[真实工业数据评测](docs/MVTEC.md) · [分类成绩](docs/mvtec/summary.csv) · [方法与公式](docs/METHOD.md) · [接入自己的图片](docs/DATA.md) · [合成实验](docs/EXPERIMENTS.md)

## 快速复现

建议使用 Python 3.11–3.13，在仓库根目录运行。需要 GPU 时先安装与本机匹配的 [PyTorch 和 torchvision](https://pytorch.org/get-started/locally/)。默认自动选择 CUDA 或 CPU。

~~~bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux 请改用 source .venv/bin/activate
python -m pip install -r requirements.txt
python -m patchlens demo data/ring
python -m patchlens eval data/ring --out runs/base
~~~

程序优先加载 Torch Hub 缓存中的 dinov2_vits14_pretrain.pth。没有缓存时由 timm 联网获取预训练权重。离线运行可在 eval 命令末尾加 --weights 路径，使用官方 ViT-S/14 无 register 版本。生成数据和单元测试不需要下载权重。

打开 runs/base/gallery.png 查看结果。metrics.json 保存配置、划分和指标，scores.csv 记录逐图分数，maps.npz 存放与表格行顺序相同的浮点热图。为保留实验记录，重复运行请指定新的空输出目录。

## MVTec AD 真实工业实验

实测 15 类、1725 张测试图。按类别宏平均，图像 F1 为 89.45%，像素 F1 为 34.27%，前景 IoU 为 22.24%。

~~~bash
python -m patchlens.download bottle screw toothbrush
python -m patchlens benchmark data/mvtec --categories bottle screw toothbrush --out runs/three
~~~

每类独立校准图像和像素两套阈值，输出图像 F1、像素 F1（Dice）、前景 IoU、AUROC、精确率、召回率及混淆计数。新版预览新增预测掩码列，便于与标注逐图比较。[下载地址与评估口径](docs/MVTEC.md)

## 合成零件实验

固定同一批测试零件，仅改变光照或参考库增强。每组有 24 张正常图、36 张异常图。下表中误报和漏报均按局部特征阈值统计。

| 测试光照 | 参考库 | CLS AUROC | Patch AUROC | 像素 AUROC | 误报 | 漏报 |
|---|---|---:|---:|---:|---:|---:|
| 常规 | 原图 | 0.9711 | 1.0000 | 0.9955 | 0/24 | 0/36 |
| 常规 | 加阴影 | 0.9711 | 1.0000 | 0.9955 | 0/24 | 0/36 |
| 侧光 | 原图 | 0.8553 | 0.9595 | 0.9638 | 21/24 | 0/36 |
| 侧光 | 加阴影 | 0.9965 | 1.0000 | 0.9936 | 0/24 | 4/36 |

**侧光下，增强参考库消除了这批图的 21 次误报，也漏掉了 4 处污渍。** 即使所有异常图都排在正常图前面，正常光照下校准的阈值仍可能过高。详见[失败样本与复现实验](docs/EXPERIMENTS.md)。

这些数字来自固定种子的程序合成图，增强方式针对已观察到的光照问题设计。它们与 MVTec AD 的结果分开报告，均未在实际生产线上验证。

## 开发与参考

~~~bash
python -m unittest discover -s tests -v
~~~

- [DINOv2 官方仓库](https://github.com/facebookresearch/dinov2) 与[论文](https://arxiv.org/abs/2304.07193)提供视觉表征和预训练模型背景。模型通过 [timm](https://github.com/huggingface/pytorch-image-models) 加载。
- [PatchCore](https://github.com/amazon-science/patchcore-inspection) 与[论文](https://arxiv.org/abs/2106.08265)提供正常局部特征记忆库思路。这里使用 DINOv2 最后一层、全量余弦近邻与 top-k 均值，未实现原论文的核心集采样与加权打分。
- 仓库包含代码、文档、合成示例和实验记录，不分发预训练权重或第三方数据集。
