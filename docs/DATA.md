# 接入自己的零件照片

## 只做推理

按同一工位、同一零件型号建立正常参考库。将至少 17 张正常图放在 data/part/train/good，待检图直接放在 data/inbox。两处不要放重复图或同一帧的裁剪副本。默认随机选 5 张作为参考，另取 12 张估计阈值。只有 8 张时可试用 --shots 3 --cal 5，但小样本阈值容易波动。

~~~bash
python -m patchlens eval data/part --predict data/inbox --out runs/inbox
~~~

读取 predictions.csv 中的 score、threshold 和 alert。每张图对应一幅灰度距离图，越亮表示与参考库的局部外观差异越大。灰度 255 对应 2 倍阈值及以上。图像级告警依据最高 k 个网格距离的均值，不能把亮区面积直接解释成缺陷尺寸。

## 做有标签评估

按 MVTec AD 风格组织单个类别，根目录直接指向产品类别。支持 PNG、JPG、JPEG 和 BMP。掩码必须是单通道黑底白前景 PNG，文件名为原图主名加 _mask.png。

~~~text
data/part/
├── train/good/                # 仅正常图
├── test/good/                 # 独立正常图
├── test/scratch/010.png       # 每种缺陷一个目录
└── ground_truth/scratch/010_mask.png
~~~

~~~bash
python -m patchlens eval data/part --out runs/part --size 336 --batch 2
~~~

拍摄时分开采集参考、校准和测试批次。程序对 train/good 下文件排序后按 seed 洗牌切分，无法识别近重复帧。若要按批次固定校准集，请先检查 metrics.json 的 references、calibration 清单，或修改切分逻辑使用自己的列表。测试集只用于评估。改变图像尺寸、参考库或 k 后必须重新校准。

## 资源与限制

- 输入直接缩放成正方形。长宽比差异大时，建议先用固定工装区域裁剪并同步变换掩码。
- 224 像素输入对应 16×16 个 patch。插值可以平滑显示，无法恢复低于特征网格分辨率的精确轮廓。
- 显存不足先减小 --batch，再降低 --size 到 14 的正整数倍（最小 28）。匹配分块计算，所有参考向量仍保存在设备内存中。像素 AUROC 在内存中一次性计算，建议逐类评测。
- 使用真实生产图时保留在本地。发布前检查照片、标注和模型权重的使用条件。仓库忽略 data、runs 和常见权重文件。
