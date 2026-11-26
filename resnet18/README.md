# CIFAR-10 半监督学习实验 · Pseudo-Label

实验十「半监督学习实验」的可运行实现：在 CIFAR-10 上用 4000 张带标签数据 + 46000 张无标签数据做
Pseudo-Label 自训练，并与纯监督基线、全监督上界对比。

## 一、环境（Windows + conda）

| 项 | 值 |
| --- | --- |
| Python | 3.12（conda 环境 `machinelearn`） |
| PyTorch | 2.x + CUDA |
| GPU | RTX 4060 Laptop（8 GB），单卡 |
| 数据集 | CIFAR-10（60000 张 32×32 彩色图，10 类） |
| 带标签 | 4000 张（每类 400，`data-local/labels/cifar10/4000_balanced_labels/10.txt`） |

## 二、先自检环境

```bash
cd pseudo_label-pytorch
python resnet18/scripts/check_env.py
```

七项逐条检查，缺什么直接告诉你要装什么；全绿（`结论：环境就绪`）再往下走。
只想快速确认依赖和显卡时加 `--quick`。

| 检查项 | 内容 |
| --- | --- |
| 1. Python 解释器 | 是否 Windows 应用商店占位符、版本是否 3.8~3.12、是否在 conda 环境 |
| 2. 依赖 | torch / torchvision / tensorboardX / matplotlib / pillow / tensorboard 及版本 |
| 3. 显卡 | nvidia-smi 驱动、torch 是否 GPU 版、显存、真跑一次前向+反向 |
| 4. Windows 运行时 | 训练入口有无 `__main__` 保护（spawn 必需）、OpenMP 冲突、路径长度 |
| 5. 数据集 | train+val 50000 / test 10000 / 10 类、内存缓存是否已生成 |
| 6. 标签文件 | 4000 行、每类 400 均衡、文件名能否对上训练集 |
| 7. 代码与磁盘 | 关键文件齐全、三处关键修复是否在位、输出目录可写、磁盘余量 |

## 三、一次性准备（数据解包 + 内存缓存）

```bash
# 1) 把 cifar-10-batches-py 解包成 ImageFolder 结构 -> data-local/images/cifar/cifar10/by-image/{test,train+val}
python data-local/unpack/unpack_local.py

# 2) 首次训练会自动把图片读进内存并缓存为 data-local/cache/cifar10_{train,test}.npz（约 162 MB）
```

> 之所以不用 `torchvision.ImageFolder` 逐张 PIL 读图：5 万张 32×32 小图实测 **117 s/epoch**，
> 150 epoch 要 5 小时。改成整个数据集驻留内存 + 张量上做增强后，**单 epoch 约 52 s**，
> 150 epoch 约 2 小时 10 分（RTX 4060 Laptop）。

## 四、跑实验（三条命令，各自独立）

```bash
# 主实验：Pseudo-Label，4000 标签 + 46000 无标签，150 epoch
python resnet18/scripts/run_cifar10_pseudo.py --mode pseudo --epochs 150 --tag pseudo_ep150

# 对照 1：纯监督基线，只用 4000 标签
python resnet18/scripts/run_cifar10_pseudo.py --mode supervised --epochs 150 --tag supervised_ep150

# 对照 2：全监督上界，50000 张全部带标签
python resnet18/scripts/run_cifar10_pseudo.py --mode full --epochs 150 --tag full_ep150
```

每次运行会：

- 把训练曲线写进 `resnet18/output/runs/<tag>/`（tensorboard 事件文件）
- 把最优模型存到 `resnet18/output/ckpt_<tag>/model_best.pth`，每 10 epoch 存一次 `model_epoch_N.pth`

### 看 TensorBoard 曲线（作业要求的 train loss）

```bash
tensorboard --logdir resnet18/output/runs
```

浏览器打开 http://localhost:6006 。标量面板里能看到
`train_epoch_loss`、`test_epoch_loss`、`train_labeled_loss`、`train_unlabeled_loss`、
`train_epoch_accuracy`、`test_epoch_accuracy`、`unlabeled_weight`（伪标签权重斜坡）。

> 若环境里没有 `tensorboard` 包，事件文件仍会正常写盘，可以改用第四节的脚本直接出图，
> 效果等价（脚本自己解析事件文件，不依赖 tensorboard 包）。

## 五、评估与出图（训练完之后）

```bash
# 1) 在测试集上算正确率、混淆矩阵、每类指标、置信度分桶
python resnet18/scripts/evaluate.py resnet18/output/ckpt_pseudo_ep150/model_best.pth --tag pseudo --out resnet18/output/eval

# 2) 画报告用图：训练曲线 / 混淆矩阵 / 预测样例 / 置信度
python resnet18/scripts/make_figures.py \
    --runs "resnet18/output/resnet18/output/runs/pseudo_ep150:伪标签" "resnet18/output/runs/supervised_ep150:纯监督" \
    --eval resnet18/output/eval --eval-tag pseudo --out resnet18/output/figs
```

产物：

| 文件 | 内容 |
| --- | --- |
| `resnet18/output/eval/<tag>_metrics.json` | 正确率、错误率、混淆矩阵、每类 P/R/F1、置信度分桶 |
| `resnet18/output/eval/<tag>_preds.npz` | 全部 10000 张的 logits / 概率 / 预测 / 真实标签 |
| `resnet18/output/figs/fig_curves.png` | (a) 损失曲线 (b) 测试集正确率曲线，多条 run 叠加 |
| `resnet18/output/figs/fig_confusion_<tag>.png` | 行归一化混淆矩阵 |
| `resnet18/output/figs/fig_samples_<tag>.png` | 12 张预测样例（上排正确、下排错误） |
| `resnet18/output/figs/fig_confidence_<tag>.png` | 置信度区间 vs 该区间正确率 |

## 六、算法说明

Pseudo-Label（Lee, 2013）的损失：

```
L = (1/N_L) Σ_{i∈L} CE(f(x_i), y_i)
  + α(t) · (1/N_U) Σ_{j∈U} CE(f(x_j), argmax_k f_k(x_j))
```

权重斜坡（代码见 `util/Trainer.py` 的 `unlabeled_weight()`）：

```
α(t) = 0                              , t ≤ T1
     = (t − T1)/(T2 − T1) · α_f        , T1 < t < T2
     = α_f                             , t ≥ T2
```

默认 `T1=30, T2=100, α_f=0.3`：前 30 epoch 纯监督热身，让模型先有基本判别力；
之后 70 epoch 线性升到 0.3，避免早期伪标签噪声污染。

## 七、代码结构

| 文件 | 作用 |
| --- | --- |
| `resnet18/main.py` | 训练主流程：数据加载、损失、优化器、学习率调度、TensorBoard |
| `resnet18/util/Trainer.py` | `PseudoLabel` 训练器：权重斜坡、单 epoch 迭代、train/test/loop、存盘 |
| `resnet18/util/fastdata.py` | `ArrayFolder`：数据集驻留内存 + 张量级数据增强（替代慢速 ImageFolder） |
| `resnet18/util/datasets.py` | `TwoStreamBatchSampler`（每 batch 一半有标签一半无标签）、`relabel_dataset` |
| `resnet18/scripts/run_cifar10_pseudo.py` | 实验入口：`--mode {pseudo,supervised,full}` |
| `resnet18/scripts/evaluate.py` | 测试集评估：正确率、混淆矩阵、每类指标、置信度分桶 |
| `resnet18/scripts/make_figures.py` | 解析 tensorboard 事件文件并出报告用图 |
| `data-local/unpack/unpack_local.py` | 把 `cifar-10-batches-py` 解包成 ImageFolder 结构 |

## 八、相对原始仓库修掉的 bug

| # | 位置 | 问题 | 修法 |
| --- | --- | --- | --- |
| 1 | `main.py` | `nn.CrossEntropyLoss(reduce=False)` 在新版 torch 报错 | 改 `reduction='none'` |
| 2 | `util/Trainer.py` | `unlabeled_weight()` 用了未定义的 `af` | 改 `self.af` |
| 3 | `util/Trainer.py` | `global_step += batch_idx` 步数错乱 | 每 batch `+1` |
| 4 | `experiments/cifar10_test.py` | 硬编码 `gpu=3`、`is_parallel=True`，单卡崩 | 改 `gpu=0`、`is_parallel=False`，并加多卡保护 |
| 5 | `main.py` | tensorboardX 2.6 不再接受 `comment` 拼路径 | 改显式 `logdir=` |
| 6 | `util/Trainer.py` | 准确率除以 `labeled_bs` 但含无标签样本 → 超过 100% | 只统计 `targets.ne(NO_LABEL)` |
| 7 | `main.py` | `criterion` 只在 `loss=='soft'` 分支定义 | 统一创建 |
| 8 | `util/Trainer.py` | DataParallel 存盘带 `module.` 前缀 | 存盘前取 `self.model.module` |
| 9 | **`util/fastdata.py`** | **`__getitem__` 返回原始标签而非 `relabel_dataset` 改写后的标签 → 无标签损失恒为 0，伪标签完全失效** | **返回 `self.imgs[index][1]`** |

第 9 条是致命 bug：原始实现里 `relabel_dataset` 把无标签样本的标签改成 `NO_LABEL=-1`
写进 `dataset.imgs`，但 `__getitem__` 读的是另一份 `self.y`，导致无标签样本仍带真实标签、
无标签损失恒等于 0 —— 表面上在跑 Pseudo-Label，实际退化成纯监督。修复后日志里
`unlabeled loss` 从 0.000 变成 0.489 → 0.411，伪标签通路才真正打通。
