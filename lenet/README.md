# lenet —— LeNet 上的 Pseudo-Label 半监督实验

把仓库里 `resnet18/` 那套 CIFAR-10 半监督流程抽出来，换成 LeNet 系列模型，做成一个**能独立跑的子项目**：只依赖 `torch` / `numpy` / `matplotlib`，不 import 上级目录的任何模块。

```
lenet/
├── models/lenet.py      三个 LeNet 变体（原版 / 加宽小号 / 加宽+BN+Dropout）
├── core/
│   ├── data.py          ArrayFolder、标签重写、双流采样器
│   ├── trainer.py       Pseudo-Label 训练器（含 alpha 斜坡、AMP、断点续训）
│   ├── common.py        路径解析、DataLoader/优化器/调度器工厂
│   └── logutil.py       同时写屏幕和日志文件
├── train.py             训练入口（pseudo / supervised / full 三种模式）
├── evaluate.py          测试集评估（正确率、混淆矩阵、每类 P/R/F1、置信度分桶）
├── verify.py            5 组接线自检，不训练也能确认代码是通的
├── make_figures.py      训练曲线 / 混淆矩阵 / 每类指标 / 预测样例四张图
└── output/              runs（tensorboard 事件）、ckpt、eval、figs、logs
```

## 方法

Pseudo-Label 是半监督里最直接的一种做法：

1. 每批数据一半有标签、一半没标签（`TwoStreamBatchSampler` 保证配比）；
2. 有标签那半算正常的交叉熵；
3. 没标签那半先用当前模型预测，取 `argmax` 当**伪标签**，也按交叉熵算损失；
4. 两部分加权相加，伪标签那部分前面乘一个随时间爬升的系数：

$$\alpha(t)=\begin{cases}0 & t\le T_1\\ \dfrac{t-T_1}{T_2-T_1}\cdot\alpha_f & T_1<t<T_2\\ \alpha_f & t\ge T_2\end{cases}$$

默认 `T1=30, T2=100, αf=0.3`。开头让 α=0，是为了先让模型在有标签数据上"站稳"，再让它去相信自己给出的伪标签；否则前期预测基本是随机的，伪标签等于往损失里灌噪声。

损失按下面的方式归一化（`N_l` 是本批有标签样本数，`N_u` 是无标签样本数）：

$$\mathcal{L}=\frac{1}{N_l}\sum_{i\in\mathcal{L}}\mathrm{CE}(y_i,\hat y_i)+\alpha(t)\cdot\frac{1}{N_u}\sum_{j\in\mathcal{U}}\mathrm{CE}(\hat y_j,\hat y'_j)$$

实现上把无标签样本的标签置为 `NO_LABEL=-1`，用一个 `ignore_index=-1` 的 `CrossEntropyLoss(reduction='none')` 一次算完，再按掩码把两部分分开求和——这样不用写两个前向。

## 模型

| 名字 | 说明 | 参数量 |
| --- | --- | --- |
| `lenet5` | 原版 LeNet-5，单通道 28×28，`6→16` 通道 | 62,006 |
| `lenet_cifar_small` | 通道减半的 CIFAR 版，`16→32`，fc `128→64` | 285,274 |
| `lenet_cifar` | **默认**，`32→64`，conv 后接 BN，fc1 后接 Dropout(0.3) | 1,136,810 |

`lenet_cifar` 相对原版的改动只有三处，都是为了让 32×32 彩色图训得动：

- 输入通道 `1→3`，第一层卷积改成 `5×5, padding=2`，让 32×32 的图过完两次池化还是 8×8；
- 通道数 `6/16 → 32/64`，原版的通道数在 CIFAR 上容量不够；
- 卷积后加 BatchNorm、fc1 后加 Dropout，半监督下伪标签本身带噪声，正则化不能省。

## 数据

CIFAR-10，有标签 4000 张（`4000_balanced_labels/10.txt`），其余 46000 张当作无标签。加载顺序是：

1. 显式给的 `.npz`；
2. `--datadir/train+val` 下的 png 目录；
3. `--npz-dir` 下的 `cifar10_train.npz` / `cifar10_test.npz`。

第 3 条是给这个仓库准备的——`data-local/images/.../by-image/` 现在只剩 `.keep`，真实数据在 `data-local/cache/*.npz` 里，`core/common.py:resolve_data()` 会自动找到它。所以在仓库里直接跑不用传任何路径参数。

增强只有两样：随机平移（padding 4 后随机裁回 32×32）和随机水平翻转。半监督实验里增强越强，伪标签越不准，这里刻意保守。

## 用法

先自检（不训练，10 秒左右）：

```bash
python verify.py
```

半监督训练（4000 有标签 + 46000 无标签，80 epoch）：

```bash
python train.py --mode pseudo --epochs 80 --tag lenet_pseudo_ep80
```

对照实验——只用 4000 张有标签，跑纯监督：

```bash
python train.py --mode supervised --epochs 80 --tag lenet_sup_ep80
```

再一个上界——50000 张全用上：

```bash
python train.py --mode full --epochs 80 --tag lenet_full_ep80
```

换模型（比如参数量只有 1/4 的 `lenet_cifar_small`，或者原版 `lenet5`）：

```bash
python train.py --mode pseudo --model lenet_cifar_small --epochs 80 --tag small_pseudo
```

评估 + 出图：

```bash
python evaluate.py output/ckpt/lenet_pseudo_ep80/model_best.pth --tag lenet_pseudo_ep80
python make_figures.py --runs output/runs/lenet_pseudo_ep80 --tag lenet_pseudo_ep80
```

多组实验画在一张图上对比：

```bash
python make_figures.py \
    --runs output/runs/lenet_sup_ep80:纯监督 \
           output/runs/lenet_pseudo_ep80:Pseudo-Label \
           output/runs/lenet_full_ep80:全监督上界
```

训练曲线可以直接用 tensorboard 看：

```bash
tensorboard --logdir output/runs
```

## 参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--mode` | `pseudo` | `pseudo` 双流 / `supervised` 只用有标签 / `full` 全用上 |
| `--model` | `lenet_cifar` | `lenet5`、`lenet_cifar_small`、`lenet_cifar` |
| `--epochs` | 80 | |
| `--batch-size` | 128 | pseudo 模式下其中一半有标签 |
| `--labeled-batch-size` | 0 | 0 表示自动取 `batch_size/2` |
| `--lr` | 1e-3 | Adam + 余弦退火到 1e-4 |
| `--weight-decay` | 5e-4 | |
| `--t1 / --t2 / --af` | 30 / 100 / 0.3 | α 斜坡的三个参数 |
| `--workers` | 2 | 开不了多进程时会自动退回 0 |
| `--threads` | 0 | 0 表示取 `min(4, 核数)`，见下面的说明 |
| `--amp` | 1 | 混合精度 |
| `--resume` | | 传目录或权重路径，从断点续训 |

`--epochs 80` 时 `T2=100 > 80`，α 只会爬到 0.24 就到头了。想完整走一遍斜坡，要么把 `--t2` 调小（比如 `--t2 60`），要么把 epoch 数拉到 100 以上。

## 产物

```
output/
├── runs/<tag>/            tensorboard 事件文件（loss / acc / alpha 曲线）
├── ckpt/<tag>/model_best.pth   测试集上最好的那个权重
├── eval/<tag>_metrics.json     正确率、混淆矩阵、每类 P/R/F1、置信度分桶
├── eval/<tag>_preds.npz        全部 10000 张的 logits / 概率 / 预测 / 真实标签
├── figs/fig_curves.png         三合一曲线图
├── figs/fig_confusion.png      行归一化混淆矩阵
├── figs/fig_per_class.png      每类 Precision / Recall 柱状图
├── figs/fig_samples.png        2×6 预测样例（上排对、下排错）
└── logs/*.log                  屏幕输出存档
```

## 已知限制

- **没有开多进程就跑不满 GPU**。这个环境里 `multiprocessing.Pipe()` 会 `PermissionError: [WinError 5]`，`build_loaders` 探测到就退回 `workers=0`，一个 epoch 会慢一些，但结果完全一样。换到正常机器上 `--workers 4` 就能吃满。
- **线程数默认压到 4**。torch 默认按核数开 OpenMP 线程（32 核机器就是 32 个），但 LeNet 每个 batch 的计算量很小，线程抢锁的开销比计算还大；`workers=0` 时数据增强也在主进程里跑，开满线程会直接把 CPU 打满。实测 4 线程时一个 epoch 约 17 秒，CPU 占用正常。
- **数据只能从 npz 读**。`by-image/` 目录当前是空的，如果想用 png 路径，把 CIFAR-10 解压成 `<datadir>/train+val/<文件名>` 和 `<datadir>/test/<文件名>` 的布局即可。
- **`lenet5` 直接跑 CIFAR 效果会很差**。它是给 28×28 单通道设计的，第一层只有 6 个通道、输入要转灰度，放在这个数据集上主要是当"容量下限"的参照。
- **半监督的收益依赖有标签比例**。4000/50000 = 8% 是有收益的区间；如果把标签文件换成 1000 张，α 和 T1/T2 都要重新调，否则伪标签会主导训练把模型带偏。

## 参考

- Lee, D.-H. *Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method for Deep Neural Networks.* ICML Workshop on Challenges in Representation Learning, 2013.
- LeCun, Y. et al. *Gradient-Based Learning Applied to Document Recognition.* Proceedings of the IEEE, 1998.
