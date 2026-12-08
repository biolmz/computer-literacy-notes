# TensorFlow 动手实验教程

面向零基础读者的 TensorFlow 2.1 实验教程。全部内容以可运行的实验组织：每个实验都有独立源码、数据、运行输出、图表和一本排版好的 PDF 讲义。

## 目录结构

```
tensorflow/
├─ tutorial_pdf/          11 本实验讲义（PDF）
├─ experiments/           每个实验的源码、数据、图表、运行日志
│  ├─ exp01/ ... exp11/
├─ tex/                   讲义的 LaTeX 源码与共享样式
├─ environment/
│  └─ environment.yml     可复现的 conda 环境
└─ README.md
```

每个 `experiments/expNN/` 内包含：

- `expNN_*.py`：实验源码（自包含，可直接运行）
- `data/`：实验数据（CSV / NPZ / JPG / 模型文件）
- `figures/`：脚本生成的图表
- `output.txt`：完整运行输出

## 环境

教程统一使用 conda 环境 `TF2.1`（TensorFlow 2.1.0 / Python 3.7）。

已有环境：

```bash
conda activate TF2.1
python -c "import tensorflow as tf; print(tf.__version__)"
```

从零创建：

```bash
conda env create -f environment/environment.yml
conda activate TF2.1
```

> 版本提示：TF 2.1 需要 `numpy==1.18.5` 与 `h5py==2.10.0`。
> 使用 numpy 1.21 会导致 LSTM 报 `Cannot convert a symbolic Tensor`，
> 使用 h5py 3.x 会导致加载 `.h5` 时报 `'str' object has no attribute 'decode'`。

## 运行实验

```bash
cd experiments/exp01
python exp01_tensor_basics.py
```

脚本会把图表写入同目录的 `figures/`，数据写入 `data/`。

> 受随机种子、CPU 浮点误差与设备差异影响，重跑时的指标末位可能与讲义中的数值略有出入，
> 属于正常波动；讲义中的数值均来自随附的 `output.txt`。

## 实验清单

| # | 讲义 | 主题 | 关键产出 |
|---|------|------|----------|
| 01 | [张量：一切数据的容器](tutorial_pdf/实验01_张量一切数据的容器.pdf) | 张量、shape、dtype、Variable、Eager | 张量阶示意图 |
| 02 | [张量运算与广播](tutorial_pdf/实验02_张量运算与广播.pdf) | 逐元素运算、广播、matmul、形状变换 | 广播示意图、图像变换 |
| 03 | [自动微分](tutorial_pdf/实验03_自动微分.pdf) | GradientTape、偏导、二阶导、梯度下降 | 下降轨迹与损失曲线 |
| 04 | [手写线性回归](tutorial_pdf/实验04_手写线性回归.pdf) | 训练循环四步、MSE、最小二乘对照 | 拟合直线与损失曲线 |
| 05 | [Keras 二分类](tutorial_pdf/实验05_Keras二分类.pdf) | 两层 MLP、sigmoid、交叉熵、决策边界 | 概率场与决策边界 |
| 06 | [Fashion-MNIST 全流程](tutorial_pdf/实验06_FashionMNIST全流程.pdf) | tf.data、Flatten、混淆矩阵、错误分析 | 85.4% 分类器 |
| 07 | [过拟合与正则化](tutorial_pdf/实验07_过拟合与正则化.pdf) | Dropout、L2、早停 | 四种配置对比 |
| 08 | [卷积神经网络](tutorial_pdf/实验08_卷积神经网络.pdf) | 卷积、池化、特征图、数据增强 | 88.5% CNN |
| 09 | [迁移学习](tutorial_pdf/实验09_迁移学习.pdf) | MobileNetV2、冻结、微调、BN | 五类 CIFAR 分类 |
| 10 | [LSTM 时间序列](tutorial_pdf/实验10_LSTM时间序列.pdf) | 滑动窗口、LSTM、自回归预测 | 未来 200 步预测 |
| 11 | [保存导出与部署](tutorial_pdf/实验11_保存导出与部署.pdf) | H5、SavedModel、TFLite、量化 | 体积与速度基准 |

## 数据说明

- `exp04`、`exp05`、`exp10` 的数据由脚本按固定随机种子生成，同时保存为 CSV；
- `exp06`—`exp08` 共用 `exp06/data/fashion_subset.npz`（12000 训练 + 2000 测试）；
  文件缺失时脚本会自动从 Keras 下载并重新生成；
- `exp09` 首次运行会下载 CIFAR-10 并抽取 5 类、保存为 JPG；之后直接读取本地图片；
- `exp11` 依赖 `exp08/data/fashion_cnn.h5`，请先运行实验 08。

## 重新生成 PDF

讲义源码位于 `tex/`，共享样式为 `tex/preamble.tex`。在 `tex/` 目录下执行：

```bash
xelatex exp01.tex
```

需要 TeX Live 或 MiKTeX，并安装 `ctex`、`tcolorbox`、`listings` 等宏包。
中文字体使用 Windows 自带的 SimSun / SimHei / NSimSun / Microsoft YaHei。
