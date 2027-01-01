# 实验记录 · 光照偏移如何改变报警结果

## 复现命令

从空目录开始，在仓库根目录依次执行。若已完成 README 快速复现，跳过前两行。

~~~bash
python -m patchlens demo data/ring
python -m patchlens eval data/ring --out runs/base
python -m patchlens eval data/ring --shadows --out runs/control
python -m patchlens demo data/side --shift
python -m patchlens eval data/side --out runs/stress
python -m patchlens eval data/side --shadows --out runs/aug
~~~

实测环境为 Windows、RTX 5060 Laptop 8 GB、Python 3.13、PyTorch 2.14.1+cu130、timm 1.0.32、NumPy 2.5.5、Pillow 13.0.0、scikit-learn 1.9.1。使用官方格式本地权重。不同设备与软件版本可能造成小幅数值差异。

| 运行 | 配置与指标 | 逐图数据 | 代表样例 |
|---|---|---|---|
| 原始 | [base](base/metrics.json) | [CSV](base/scores.csv) | [PNG](base/gallery.png) |
| 仅增强 | [control](control/metrics.json) | [CSV](control/scores.csv) | [PNG](control/gallery.png) |
| 仅侧光 | [stress](stress/metrics.json) | [CSV](stress/scores.csv) | [PNG](stress/gallery.png) |
| 侧光与增强 | [aug](aug/metrics.json) | [CSV](aug/scores.csv) | [PNG](aug/gallery.png) |

## 控制变量

每次生成 20 张正常训练图，其中 5 张建库、12 张校准、3 张未用。测试使用独立种子，三种缺陷各 12 张。侧光实验将测试图从左到右的亮度增益设为 0.42 到 1.15。训练图和标注保持不变。

启用 --shadows 后，每张参考图增加两种相反方向的线性阴影，增益从 0.5 到 1.0。参考库向量数增至原来的三倍。两套库分别使用相同的正常校准图计算阈值。没有根据测试标签选择分数阈值。

## 失败案例 · 为什么图像 AUROC 达到 1 还会漏检

![侧光增强后，最后一行的污渍被放行](aug/gallery.png)

查看最后一行 test/stain/000.png。局部特征仍在污渍处给出较高响应，但图像分数只有 0.1452，低于告警阈值 0.1536。其余三个漏检也来自污渍，缺口和划痕各检出 12/12。AUROC 评价排序，运行中的告警依赖一个固定分界点。

下一轮可另采侧光下的正常校准图，并用未参与方案设计的新零件评估误报率和分缺陷召回率。避免直接从这 60 张测试图中挑选最佳阈值。合成缺陷的形状和光照变化有限，现有结果仅用于研究流程与定位误差。
