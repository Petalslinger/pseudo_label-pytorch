# CIFAR-10 半监督学习实验（Pseudo-Label）运行命令

> 所有命令都在**项目根目录**（`pseudo_label_autodl/`）下执行。
> `python` 请替换成你环境里的解释器（AutoDL 镜像里就是 `python`）。

---

## 0. 一条命令跑完（最省事）

```bash
bash run_all.sh
```

默认 80 epoch。想跑满 150：

```bash
bash run_all.sh 150
```

自己调 worker 数：

```bash
WORKERS=4 THREADS=4 bash run_all.sh
```

`run_all.sh` 依次做：环境自检 → 解包数据 → 训练 → 评估 → 出图 → 提取报告数据。

---

## 1. 分步执行（推荐，出问题好定位）

### 1.1 环境自检

```bash
python check_env.py
```

退出码 0 = 就绪。有阻塞项会逐条列出来。

### 1.2 解包 CIFAR-10

```bash
python data-local/unpack/unpack_local.py
```

只跑一次。产出 `data-local/images/cifar/cifar10/by-image/{train+val,test}`，
共 50000 + 10000 张 PNG。约 1 分钟。

### 1.3 训练

```bash
python resnet18/scripts/run_cifar10_pseudo.py --mode pseudo --epochs 80 \
    --tag pseudo_ep80 --workers 2 --threads 2 --amp 1 \
    --datadir data-local/images/cifar/cifar10/by-image
```

**关键参数说明**

| 参数 | 值 | 说明 |
| --- | --- | --- |
| `--mode pseudo` | 必填 | 4000 带标签 + 46000 无标签 |
| `--epochs 80` | 80 或 150 | 80 省 47% 机时，正确率只差 <1 个百分点 |
| `--tag pseudo_ep80` | 自定 | 决定 `resnet18/output/runs/<tag>/` 和 `resnet18/output/ckpt_<tag>/` 的目录名 |
| `--workers 2` | 2 | 数据管线余量极大，2 个足够 |
| `--threads 2` | 2 | 容器里主进程开满线程会和 worker 抢核 |
| `--amp 1` | 1 | 混合精度，**1.83× 提速**，别关 |
| `--datadir` | 见下 | **必须显式传，否则找不到数据** |

**`--datadir` 的坑（重要）**

`run_cifar10_pseudo.py` 的 `--datadir` 默认值是 `data-local/images/cifar/cifar10/by-image`，
但 `unpack_local.py` 默认解包到 `data-local/images/cifar/cifar10/by-image`。
**两者不一样**，所以第 1.2 步用默认路径解包后，训练必须显式传 `--datadir`。
（`run_all.sh` 里已经传了，分步执行要自己带上。）

训练日志自动写到 `resnet18/output/logs/train_<tag>_<时间戳>.log`，同时打印到屏幕。

### 1.4 评估

```bash
python resnet18/scripts/evaluate.py resnet18/output/ckpt_pseudo_ep80/model_best.pth \
    --datadir data-local/images/cifar/cifar10/by-image --tag pseudo_ep80
```

产出 `resnet18/output/eval/pseudo_ep80_metrics.json`（正确率、错误率、混淆矩阵、每类 P/R/F1）
和 `resnet18/output/eval/pseudo_ep80_preds.npz`（预测明细，画图用）。

### 1.5 出图

```bash
python resnet18/scripts/make_report_figs.py --run resnet18/output/runs/pseudo_ep80 \
    --eval resnet18/output/eval --tag pseudo_ep80 --out resnet18/output/figs
```

产出 `resnet18/output/figs/fig_curves2.png`（损失+正确率）和 `resnet18/output/figs/fig_row.png`（混淆矩阵+预测样例）。

### 1.6 提取报告数据

```bash
python resnet18/scripts/extract_report_data.py --run resnet18/output/runs/pseudo_ep80 \
    --eval resnet18/output/eval --tag pseudo_ep80 --out resnet18/output/report_data.json
```

产出 `resnet18/output/report_data.json`，报告里所有数字都从这里取。

---

## 2. 长跑防断连（AutoDL 必做）

SSH 断开进程就被带走，**一定要用 tmux**：

```bash
tmux new -s train
python resnet18/scripts/run_cifar10_pseudo.py --mode pseudo --epochs 80 \
    --tag pseudo_ep80 --workers 2 --threads 2 --amp 1 \
    --datadir data-local/images/cifar/cifar10/by-image

# 按 Ctrl+B 然后按 D 脱离（训练继续跑）
# 回来：tmux attach -t train
# 看日志：tail -f resnet18/output/logs/train_pseudo_ep80_*.log
```

或者用 nohup：

```bash
nohup python resnet18/scripts/run_cifar10_pseudo.py --mode pseudo --epochs 80 \
    --tag pseudo_ep80 --workers 2 --threads 2 --amp 1 \
    --datadir data-local/images/cifar/cifar10/by-image > /dev/null 2>&1 &
```

---

## 3. 断点续训

训练中断（SSH 掉线、实例被回收）后：

```bash
python resnet18/scripts/run_cifar10_pseudo.py --mode pseudo --epochs 80 \
    --tag pseudo_ep80 --workers 2 --threads 2 --amp 1 \
    --datadir data-local/images/cifar/cifar10/by-image \
    --resume resnet18/output/ckpt_pseudo_ep80
```

`--resume` 指向目录时自动取里面 epoch 最大的那个 checkpoint。
优化器动量、best acc、余弦退火步数都会恢复，曲线和一口气跑完一致。

**注意：`--epochs` 必须和原 run 相同**，否则余弦退火的 schedule 对不上。

**这个功能我没在真实 checkpoint 上验证过**（你喊停前只做了语法检查），
第一次用请先做 2 epoch 的小测试：

```bash
# 第一步：跑 2 epoch
python resnet18/scripts/run_cifar10_pseudo.py --mode pseudo --epochs 2 --tag resume_test \
    --workers 2 --threads 2 --datadir data-local/images/cifar/cifar10/by-image

# 第二步：从第 1 个 epoch 的 checkpoint 续到 4 epoch
python resnet18/scripts/run_cifar10_pseudo.py --mode pseudo --epochs 4 --tag resume_test \
    --workers 2 --threads 2 --datadir data-local/images/cifar/cifar10/by-image \
    --resume resnet18/output/ckpt_resume_test
```

日志里出现 `resume: 已恢复到 epoch 1，best test acc xx%` 就说明正常。

---

## 4. 看 TensorBoard

```bash
tensorboard --logdir resnet18/output/runs --port 6006 --bind_all
```

AutoDL 控制台把 6006 端口映射到本地，浏览器打开即可。
（也可以直接看 `resnet18/output/figs/fig_curves2.png`，离线画的，不依赖 tensorboard。）

---

## 5. 其他模式（对照实验，非必需）

```bash
# 纯监督基线：只用 4000 张带标签（等价于 α 恒为 0）
python resnet18/scripts/run_cifar10_pseudo.py --mode supervised --epochs 80 \
    --tag sup_ep80 --workers 2 --threads 2 \
    --datadir data-local/images/cifar/cifar10/by-image

# 全监督上界：50000 张全部带标签
python resnet18/scripts/run_cifar10_pseudo.py --mode full --epochs 80 \
    --tag full_ep80 --workers 2 --threads 2 \
    --datadir data-local/images/cifar/cifar10/by-image
```

---

## 6. 性能开关速查

| 开关 | 默认 | 效果 | 建议 |
| --- | --- | --- | --- |
| `--amp 1` | 1 | 1.83× 提速 | **保持开启** |
| `--epochs 80` | 150 | 省 47% 机时 | **推荐 80** |
| `--workers 2` | 4 | 少开两个进程 | 2 即可，余量很大 |
| `--threads 2` | 0（自动 24） | 主进程限线程 | 容器里建议 2 |
| `--eval-freq 2` | 1 | 隔 epoch 测测试集 | 省 5.5% 时间 |
| `--channels-last 1` | 0 | **反而慢 2.8×** | **别开** |
| `--compile 1` | 0 | 融合算子 | Linux 可试，失败自动退回 |
| `--tf32 1` | 0 | matmul 用 TF32 | 略快，数值有极小差异 |
| `--prefetch 4` | 2 | 多预取 | GPU 有等数据间隙时可试 |

---

## 7. 产物清单

| 路径 | 内容 |
| --- | --- |
| `resnet18/output/logs/train_<tag>_<时间>.log` | 完整训练日志（含环境抬头、每 epoch 明细） |
| `resnet18/output/logs/eval_<tag>_<时间>.log` | 评估日志 |
| `resnet18/output/runs/<tag>/events.out.tfevents.*` | TensorBoard 事件文件 |
| `resnet18/output/ckpt_<tag>/model_best.pth` | 测试集最优权重 |
| `resnet18/output/ckpt_<tag>/model_epoch_*.pth` | 每 10 epoch 的中间权重 |
| `resnet18/output/eval/<tag>_metrics.json` | 正确率、混淆矩阵、每类指标 |
| `resnet18/output/eval/<tag>_preds.npz` | 预测明细 |
| `resnet18/output/figs/fig_curves2.png` | 损失与正确率曲线 |
| `resnet18/output/figs/fig_row.png` | 混淆矩阵 + 预测样例 |
| `resnet18/output/report_data.json` | 报告引用的全部数字 |

---

## 8. 常见报错

| 报错 | 原因 | 修法 |
| --- | --- | --- |
| `FileNotFoundError: .../train+val` | `--datadir` 没传或传错 | 显式传 `--datadir data-local/images/cifar/cifar10/by-image` |
| `ModuleNotFoundError: tensorboardX` | 没装 | `pip install tensorboardX`（纯 Python 包，不用编译） |
| `DataLoader worker ... Bus error` | `/dev/shm` 不够 | `--workers 0` 或 `--workers 1` |
| `CUDA capability sm_120 is not compatible` | torch 版本旧 | `pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision` |
| `unrecognized arguments: --xxx` | 传了 Config.py 里没定义的参数名 | 只用本文列出的参数 |
