# MVTec AD · 实验协议与复现

[官方说明](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [分类下载页面](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads) · [完整压缩包](https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz)

本项目从 MVTec 官方服务器逐类下载，例如 [Bottle](https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/bottle.tar.xz)、[Screw](https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/screw.tar.xz)、[Toothbrush](https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/toothbrush.tar.xz)。原图、真实掩码和生成的含原图预览仅保留在本地。使用数据请遵守发布方的许可。

## 下载和复现

在仓库根目录安装 requirements.txt。已有手动解压的数据可跳过下载，根目录下应直接包含 bottle、cable 等类别文件夹。

~~~bash
python -m pip install -r requirements.txt
python -m patchlens.download bottle screw toothbrush
python -m patchlens benchmark data/mvtec --categories bottle screw toothbrush --out runs/three
~~~

完整基准使用以下命令。下载器只解压图像和标注，删除临时压缩包。在成功的类别目录中留下 .complete 标记，内容是该类别的实际下载链接。再次执行时跳过已完成的类别，已有未带标记的文件夹不会被覆盖。

~~~bash
python -m patchlens.download all --jobs 4
python -m patchlens benchmark data/mvtec --out runs/full
~~~

只评估一个类别或改用不同的输出目录：

~~~bash
python -m patchlens eval data/mvtec/bottle --shots 5 --cal 12 --seed 42 --size 224 --pixel-quantile 0.995 --out runs/bottle42
~~~

## 评估单位

- 每个类别独立建库。按文件名排序并以种子 42 洗牌，取前 5 张正常训练图作参考，后 12 张正常训练图校准。其余训练图未使用。测试使用该类别 test 目录下的全部图片。没有对 DINOv2 做微调。
- 图像判别采用余弦最近邻距离最高的 5 个 patch 的均值。阈值取校准图分数的第 95 百分位，向上取整，12 张校准图时为最大值。严格大于阈值才判异常。
- 像素判别先将 16×16 距离网格双线性上采样至 224×224，真实掩码用最近邻缩放到相同尺寸。阈值取所有正常校准图像素分数的第 99.5 百分位，向上取整。每个像素独立判断，即使整图判为正常也不将预测掩码清零。显示热力图的颜色范围不影响判定。
- 使用官方测试标注计算指标，不用它选择阈值。改变尺寸、参考库、分位数等属于新的实验配置。单次固定划分无法反映随机抽样的波动。

## F1 与 IoU 怎么读

异常为正类，TP 表示命中，FP 表示误报，FN 表示漏检，TN 表示正确排除。图像指标每张图投一票。像素指标先在同一类别内累加所有图的像素计数，包含正常图上的误报。

| 指标 | 计算 | 解释 |
|---|---|---|
| Precision | TP / (TP + FP) | 报出的异常中有多少是真的 |
| Recall | TP / (TP + FN) | 真实异常中有多少被找到 |
| F1 | 2TP / (2TP + FP + FN) | 平衡精确率与召回率，像素 F1 等价于前景 Dice |
| IoU | TP / (TP + FP + FN) | 预测和真实缺陷区域的交集占并集的比例 |

分母为 0 时记 0。正常图没有真实前景，预览图将单张正常图的 IoU 显示为 n/a。summary.csv 的 macro 行对类别指标等权平均，图片、误报、漏报列为总和。不能直接把逐图 IoU 取平均来复现汇总表。此处 IoU 仅考察缺陷前景，没有把背景当独立类别求均值。

## 输出文件

| 文件 | 内容 |
|---|---|
| summary.csv | 多类别成绩和宏平均，仅 benchmark 生成 |
| 各类别/metrics.json | 模型、划分、双阈值、图像与像素混淆计数及指标 |
| 各类别/scores.csv | 逐图分数、报警标志、像素计数和分割指标 |
| 各类别/masks/ | 评估分辨率的二值预测掩码 |
| 各类别/maps.npz | 原始浮点热图，与 scores.csv 顺序一致 |
| 各类别/gallery.png | 每种缺陷按文件名选第一张，展示标注、预测、热图和决策 |

将这些结果与论文比较时，先核对输入大小、校准样本、是否报告测试集最优 F1、像素聚合方式和预训练权重。这里只报告固定阈值下的表现。

## 皮革案例 · 为什么要区分检测与定位

[皮革类别](mvtec/leather/metrics.json)的图像 F1 为 97.35%，前景 IoU 仅为 2.04%。评估尺度下，预测区域覆盖了全部 40,337 个缺陷像素，也误把 1,934,495 个正常像素当成缺陷。它能判断多数异常图片，却大幅高估了缺陷面积。后续应在独立验证数据上检查分割阈值与局部特征分辨率，避免在测试集上挑选阈值。

## 本次实测 · 15 / 15 类

共 1725 张测试图，误报 76 张，漏检 185 张。每个类别完整使用官方测试集。下表为百分比，各类指标等权平均。

| 类别 | 测试图 | 图像 F1 | 像素 F1 | 前景 IoU | 误报 | 漏检 |
|---|---:|---:|---:|---:|---:|---:|
| [bottle](mvtec/bottle/metrics.json) | 83 | 99.21% | 56.75% | 39.61% | 1 | 0 |
| [cable](mvtec/cable/metrics.json) | 150 | 84.82% | 44.20% | 28.37% | 18 | 11 |
| [capsule](mvtec/capsule/metrics.json) | 132 | 70.18% | 28.32% | 16.49% | 2 | 49 |
| [carpet](mvtec/carpet/metrics.json) | 117 | 98.89% | 15.65% | 8.49% | 2 | 0 |
| [grid](mvtec/grid/metrics.json) | 78 | 96.55% | 9.46% | 4.97% | 3 | 1 |
| [hazelnut](mvtec/hazelnut/metrics.json) | 110 | 98.57% | 53.83% | 36.83% | 1 | 1 |
| [leather](mvtec/leather/metrics.json) | 124 | 97.35% | 4.00% | 2.04% | 5 | 0 |
| [metal_nut](mvtec/metal_nut/metrics.json) | 115 | 97.83% | 60.40% | 43.26% | 1 | 3 |
| [pill](mvtec/pill/metrics.json) | 167 | 83.61% | 58.04% | 40.89% | 1 | 39 |
| [screw](mvtec/screw/metrics.json) | 160 | 60.00% | 6.35% | 3.28% | 14 | 62 |
| [tile](mvtec/tile/metrics.json) | 117 | 98.80% | 46.00% | 29.87% | 0 | 2 |
| [toothbrush](mvtec/toothbrush/metrics.json) | 42 | 93.55% | 25.82% | 14.82% | 3 | 1 |
| [transistor](mvtec/transistor/metrics.json) | 100 | 74.36% | 45.67% | 29.59% | 9 | 11 |
| [wood](mvtec/wood/metrics.json) | 79 | 93.02% | 32.99% | 19.75% | 9 | 0 |
| [zipper](mvtec/zipper/metrics.json) | 151 | 95.00% | 26.55% | 15.31% | 7 | 5 |
| **宏平均 / 合计** | 1725 | 89.45% | 34.27% | 22.24% | 76 | 185 |

~~~bash
python -m patchlens.download bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper
python -m patchlens benchmark data/mvtec --out runs/reproduce --categories bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper
~~~

### 螺丝分辨率对照

保持参考图、校准图及测试图一致，重新校准阈值。224 输入时图像 F1 为 60.00%，前景 IoU 为 3.28%。[448 输入](mvtec/screw448/metrics.json)时图像 F1 为 83.26%，前景 IoU 为 4.61%，漏检由 62 减少到 27。模型对微小缺陷的轮廓仍然不够精确。两次像素指标分别在各自输入尺寸上计算，448 结果不计入宏平均。

~~~bash
python -m patchlens eval data/mvtec/screw --size 448 --batch 2 --out runs/highres
~~~
