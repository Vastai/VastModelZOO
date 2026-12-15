# SCNet

[Improving Convolutional Networks With Self-Calibrated Convolutions](https://openaccess.thecvf.com/content_CVPR_2020/html/Liu_Improving_Convolutional_Networks_With_Self-Calibrated_Convolutions_CVPR_2020_paper.html)（CVPR 2020）

SCNet 在残差块中引入自校准卷积（Self-Calibrated Convolution，SCConv）。它从低分辨率特征中提取上下文，为原分辨率下的每个位置和通道生成权重，用这些权重调节局部卷积的响应。本目录提供 SCNet-50 分类模型及 VACC 部署配置。

## Code Source

- 官方实现与预训练权重来自 [MCG-NKU/SCNet](https://github.com/MCG-NKU/SCNet/tree/c0b5bd6aa919c00afb5815b2810e645e6a4a5976)，对应提交 `c0b5bd6`。


## Model Arch

<div align="center"><img src="../../../images/cv/classification/scnet/scnet.svg" alt="SCNet-50 整体结构及 layer2 中第二个 SCBottleneck 的双分支和残差连接" width="100%"></div>

上图以 SCNet-50 为例。`× n` 表示每个阶段的残差块数量，特征图尺寸按 `通道数 × 高 × 宽` 标注。下半部分展示了第二阶段的第二个残差块 `layer2[1]`。两条分支各输出 64 个通道，拼接后通过 `1×1` 卷积恢复到 512 个通道，再与输入相加。

### pre-processing

PyTorch 评测将图像转为 RGB，等比例缩放短边至 256，再中心裁剪至 `224×224`。默认预处理如下。

```python
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])
```

INT8 校准和 VSX 推理均将图像缩放到固定的 `256×256`，再利用 ​CenterCrop ​算子 crop 出 224 的图片，最后对其进行归一化、减均值除方差等操作。

### post-processing

分类头输出 1,000 个类别分数（logits）。[分类脚本](../common/vsx/classification.py)按分数降序排列，评测时每张图保存前 5 个类别。

### backbone

主干由输入层（Stem）和四个残差阶段组成。输入层经过卷积和最大池化，输出 `64×56×56` 的特征图。`layer2` 至 `layer4` 的首个残差块各将特征图的高、宽减半。下表列出了各阶段的 `SCBottleneck` 数量。

| 模型         | 输入层卷积    | layer1 | layer2 | layer3 | layer4 | 下采样方式                         |
| ------------ | ------------- | -----: | -----: | -----: | -----: | ---------------------------------- |
| SCNet-50     | 1 个 `7×7` |      3 |      4 |      6 |      3 | 步长为 2 的卷积                    |

每个 `SCBottleneck` 用两个独立的 `1×1` 卷积生成两路特征。普通分支用 `3×3` 卷积（K₁）提取局部特征。自校准分支按下图生成权重并调整特征。

<div align="center"><img src="../../../images/cv/classification/scnet/SC-Conv.png" alt="自校准卷积结构，K₂ 提取上下文，K₃ 提取局部特征，K₄ 处理加权结果，最后与 K₁ 分支拼接" width="100%"></div>

[上游结构图](https://github.com/MCG-NKU/SCNet/blob/c0b5bd6aa919c00afb5815b2810e645e6a4a5976/figures/SC-Conv.png)中的 K₁ 至 K₄ 分别对应源码中的 `k1`、`scconv.k2`、`scconv.k3` 和 `scconv.k4`。

1. 对自校准分支的输入 X₁ 做 `4×4`、步长为 4 的平均池化，经 K₂ 卷积提取上下文，再用最近邻插值恢复到 X₁ 的空间尺寸。
2. 将上采样结果与 X₁ 逐元素相加，通过 Sigmoid 得到权重。
3. 将 K₃ 提取的局部特征与权重逐元素相乘，再送入 K₄。

两路特征经 ReLU 后沿通道维拼接，再经 `1×1` 卷积和批归一化，与残差支路相加并通过 ReLU。若输入和输出尺寸不同，残差支路会先做投影以匹配尺寸。

### head

全局平均池化（GAP）将 `2048×7×7` 的特征图压缩为 `2048×1×1`。展平后，全连接层（FC）输出 1,000 类 logits。三款模型的编译输入均为 `[1, 3, 224, 224]`，输出为 `[1, 1000]`。

### common

- `Conv2d`、`BatchNorm2d`、`ReLU`、`Sigmoid`
- `MaxPool2d`、`AvgPool2d`、`AdaptiveAvgPool2d`、最近邻上采样
- 逐元素加法与乘法、通道拼接、展平、`Linear`

## Model Info

### 模型性能

下表为 ImageNet-1K 全部 50,000 张验证图的 **Top-1 / Top-5 准确率**。FP32 使用 PyTorch 在 CPU 上评测，FP16 和 INT8 使用 VSX 2.8.9 在 VA16 上评测。计算量和参数量取自[官方统计](https://github.com/MCG-NKU/SCNet/tree/c0b5bd6aa919c00afb5815b2810e645e6a4a5976#pretrained-models)。

| 模型          |        Top1       |         Top2     |       FLOPs (G)  | 参数量 (M)  |  输入尺寸 |
| ------------ | ----------------: | ----------------: | ---------------: | ---------: | -------- |
| SCNet-50     |       77.802%     |        93.924%    |        7.9       |      25.56 | 224×224 |

### 测评数据集说明

<div align="center"><img src="../../../images/dataset/imagenet.jpeg" alt="ImageNet 图像样例"></div>

评测使用 [ImageNet ILSVRC2012](https://image-net.org/challenges/LSVRC/2012/index.php) 验证集，包含 1,000 个类别，每类 50 张图。VSX 按图片的上一级目录名查找真实类别。INT8 校准另外使用 100 张图片估计量化范围。

### 评价指标说明

- **Top-1** 表示得分最高的类别与真实类别一致的图片占比。
- **Top-5** 表示得分前五的类别中包含真实类别的图片占比。

## Build_In Deploy

- [torch_deploy](./build_in/README.md)