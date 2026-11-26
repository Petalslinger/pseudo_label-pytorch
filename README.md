# Pseudo-Label · CIFAR-10 半监督学习

《Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method for Deep Neural Networks》(Lee, 2013)
的 PyTorch 复现，附带一套完整的实验脚手架：环境自检、训练、评估、出图、报告生成。

仓库里并排放着**两套独立实现**，各自是一个可单独运行的子项目：

| 子文件夹 | 模型 | 说明 |
| --- | --- | --- |
| [`resnet18/`](resnet18/README.md) | ResNet18 | 主线。半监督 4000 标签 + 46000 无标签，80 epoch 达到 **78.36%** 测试正确率 |
| [`lenet/`](lenet/README.md) | LeNet 系列 | 从零手写的轻量版，不依赖上级目录任何模块，三个 LeNet 变体，80 epoch 约 57% |

两套实现共用同一份数据集（`data-local/`）和同一套 Pseudo-Label 公式，但代码完全解耦，
可以分别跑、分别读，适合对照"模型容量对半监督效果的影响"。

## 目录结构

```
pseudo_label-pytorch/
├── resnet18/                     ResNet18 主线
│   ├── main.py                   训练主流程（数据/损失/优化器/调度/TensorBoard）
│   ├── util/                     Config、Trainer、datasets、fastdata
│   ├── architectures/            11 种 backbone（resnet/densenet/senet/...）
│   ├── experiments/              上游的多组实验配置
│   ├── scripts/                  训练、评估、出图、自检等全部命令行脚本
│   ├── output/                   训练产物：runs/ ckpt/ eval/ figs/ logs/
│   ├── README.md                 完整使用说明（含 9 处上游 bug 修复清单）
│   └── RUN_COMMANDS.md           分步命令手册
│
├── lenet/                       LeNet 子项目（自包含）
│   ├── core/                     data、trainer、common、logutil
│   ├── models/lenet.py           lenet5 / lenet_cifar_small / lenet_cifar
│   ├── train.py  evaluate.py  verify.py  make_figures.py
│   └── README.md
│
├── data-local/                  共享数据集（两套实现都从这里取）
│   ├── images/cifar/cifar10/by-image/   png 目录（本机已转成 npz，只剩 .keep 占位）
│   ├── cache/                   cifar10_train.npz (50000) + cifar10_test.npz (10000)
│   ├── labels/                  cifar10/{1000,4000}_balanced_labels/、cifar10_full/all.txt
│   ├── raw/cifar-10-python/     官方原始 batches
│   └── unpack/                  解包脚本（unpack_local.py / prepare_cifar10.sh）
│
├── archive/old_version_for_mnist/   最早的 MNIST 版本，仅作留档
└── .gitignore
```

## 快速开始

环境：Python 3.10+，PyTorch 2.x + CUDA（CPU 也能跑，只是慢）。依赖见
[`resnet18/scripts/requirements.txt`](resnet18/scripts/requirements.txt)。

```bash
# 1) 环境自检（7 项逐条检查，全绿再往下）
python resnet18/scripts/check_env.py

# 2) ResNet18 主线：Pseudo-Label，4000 标签 + 46000 无标签
python resnet18/scripts/run_cifar10_pseudo.py --mode pseudo --epochs 80 --tag pseudo_ep80

# 3) 在测试集上评估
python resnet18/scripts/evaluate.py resnet18/output/ckpt_pseudo_ep80/model_best.pth \
    --arch resnet18 --tag pseudo_ep80

# 4) 画报告用图
python resnet18/scripts/make_report_figs.py \
    --run resnet18/output/runs/pseudo_ep80 --eval resnet18/output/eval \
    --tag pseudo_ep80 --out resnet18/output/figs
```

LeNet 子项目单独跑（在 `lenet/` 目录下，不需要任何路径参数）：

```bash
cd lenet
python verify.py                                    # 5 组接线自检，不训练
python train.py --mode pseudo --epochs 80 --tag lenet_pseudo_ep80
python evaluate.py output/ckpt/lenet_pseudo_ep80/model_best.pth
```

## 方法

Pseudo-Label 每批一半有标签、一半无标签：

```
L = (1/N_L) Σ_{i∈L} CE(f(x_i), y_i)
  + α(t) · (1/N_U) Σ_{j∈U} CE(f(x_j), argmax_k f_k(x_j))
```

`α(t)` 从 0 线性爬到 `α_f=0.3`（`T1=30, T2=100`）——先让模型在有标签数据上站稳，
再让它相信自己给出的伪标签，否则前期伪标签全是噪声。

## 实测结果

| 模型 | 设置 | 测试正确率 | 来源 |
| --- | --- | --- | --- |
| ResNet18 | Pseudo-Label, 80 epoch（AutoDL RTX 4090D） | **78.36%**（best @ epoch 73） | [`output/report_data.json`](resnet18/output/report_data.json) |
| ResNet18 | Pseudo-Label, 150 epoch 权重 | 79.38% | 本地复评 `ckpt_pseudo_ep150` |
| LeNet-CIFAR (1.14M) | Pseudo-Label, 接线验证 | 57.14% | [`output/eval/lenet_evaltest_metrics.json`](resnet18/output/eval/lenet_evaltest_metrics.json) |

> 78.36% 那份是报告里引用的正式结果；150 epoch 的 79.38% 是本次整理时用同一份
> checkpoint 在 RTX 4060 上复评得到的，两者权重不同，不要混用。

## 上游来源

原始仓库 [iBelieveCJM/pseudo_label-pytorch](https://github.com/iBelieveCJM/pseudo_label-pytorch)，
代码参考 [pytorch-cifar@kuangliu](https://github.com/kuangliu/pytorch-cifar)、
[mean-teacher@CuriousAI](https://github.com/CuriousAI/mean-teacher)、
[senet.pytorch@moskomule](https://github.com/moskomule/senet.pytorch)。

上游代码在本仓库里修掉了 9 个 bug，其中第 9 个是致命的（伪标签通路实际没生效，
训练退化成纯监督），完整清单见 [`resnet18/README.md`](resnet18/README.md) 第八节。
