#!coding:utf-8
"""把当前实验代码 + CIFAR-10 原始数据整理成可直接上传 AutoDL 的文件夹。

产出:
    resnet18/output/dist/pseudo_label_autodl/          （默认，文件夹，直接传目录）
    resnet18/output/dist/pseudo_label_autodl.zip       （加 --zip 才压缩）

包内结构（该文件夹即为项目根目录）:
    main.py  util/  architectures/  data-local/labels/  cifar-10-python/  resnet18/scripts/
    run_all.sh   check_env.py   requirements.txt   README_AUTODL.md

用法:
    python resnet18/scripts/make_autodl_bundle.py            # 生成文件夹（含数据，约 190 MB）
    python resnet18/scripts/make_autodl_bundle.py --zip      # 额外压成 zip
    python resnet18/scripts/make_autodl_bundle.py --no-data  # 不含数据（云端自己下）
"""
import argparse
import os
import shutil
import subprocess
import sys
import zipfile

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIST = os.path.join(ROOT, 'resnet18', 'output', 'dist')
STAGE = os.path.join(DIST, 'pseudo_label_autodl')

FILES = [
    'main.py',
    'util/__init__.py', 'util/Config.py', 'util/Trainer.py',
    'util/datasets.py', 'util/fastdata.py',
    'architectures/__init__.py', 'architectures/arch.py',
    'architectures/resnet.py', 'architectures/lenet.py',
    'architectures/vgg.py', 'architectures/preact_resnet.py',
    'architectures/densenet.py', 'architectures/resnext.py',
    'architectures/senet.py', 'architectures/dpn.py',
    'architectures/shufflenet.py', 'architectures/mobilenet.py',
    'architectures/mobilenetv2.py',
    'resnet18/scripts/run_cifar10_pseudo.py', 'resnet18/scripts/evaluate.py',
    'resnet18/scripts/extract_report_data.py', 'resnet18/scripts/make_report_figs.py',
    'resnet18/scripts/make_figures.py', 'resnet18/scripts/monitor.py', 'data-local/unpack/unpack_local.py',
    'resnet18/scripts/logutil.py',
    'data-local/labels/cifar10/4000_balanced_labels/10.txt',
]

README = r'''# CIFAR-10 半监督学习实验（Pseudo-Label）— AutoDL 部署包

镜像建议：**PyTorch 2.8.0 / Python 3.12 / Ubuntu 22.04 / CUDA 12.8**
（本包已在 PyTorch 2.8 的 API 上验证；2.4 以上都可用）

## 一、上传与解压

把 `pseudo_label_autodl/` 整个文件夹传到数据盘，例如 `/root/autodl-tmp/`。
用 AutoDL 的 JupyterLab 拖拽上传、或者本地 `scp` 都可以：

```bash
# 本地终端（scp）
scp -r pseudo_label_autodl root@<实例地址>:/root/autodl-tmp/

# 或者先压成 tar 再传（体积更小，推荐）
tar czf pseudo_label_autodl.tar.gz pseudo_label_autodl/
scp pseudo_label_autodl.tar.gz root@<实例地址>:/root/autodl-tmp/
```

服务器上：

```bash
cd /root/autodl-tmp
tar xzf pseudo_label_autodl.tar.gz   # 传的是 tar 才需要
cd pseudo_label_autodl
```

如果文件夹是直接传的，`run_all.sh` 可能丢执行位，用 `bash run_all.sh` 调用即可
（不要用 `./run_all.sh`）。

## 二、一键跑完（推荐）

```bash
bash run_all.sh
```

脚本会依次完成：环境自检 → 解包 CIFAR-10 → 训练 150 epoch → 测试集评估 → 出图 → 提取报告数据。
预计在 RTX 4090 上 **10~15 分钟**跑完（本机 4060 Laptop 是 91 分钟）。

## 三、分步执行

```bash
# 0) 环境自检（缺什么会直接告诉你）
python check_env.py

# 1) 解包 CIFAR-10 成 ImageFolder 结构（只需一次，约 1 分钟）
python data-local/unpack/unpack_local.py

# 2) 训练：4000 带标签 + 46000 无标签，伪标签权重 T1=30 T2=100 af=0.3
#    日志自动写到 resnet18/output/logs/train_pseudo_ep80_<时间戳>.log
#    服务器上的推荐参数见第六节：80 epoch 省 47% 机时，正确率只差不到 1 个百分点
python resnet18/scripts/run_cifar10_pseudo.py --mode pseudo --epochs 80 \
    --tag pseudo_ep80 --workers 2 --threads 2 --amp 1 \
    --datadir data-local/images/cifar/cifar10/by-image

# 3) 测试集评估：正确率、错误率、混淆矩阵、每类 P/R/F1
python resnet18/scripts/evaluate.py resnet18/output/ckpt_pseudo_ep80/model_best.pth \
    --datadir data-local/images/cifar/cifar10/by-image --tag pseudo_ep80

# 4) 出图（损失/正确率曲线、混淆矩阵、预测样例）
python resnet18/scripts/make_report_figs.py --run resnet18/output/runs/pseudo_ep80 \
    --eval resnet18/output/eval --tag pseudo_ep80 --out resnet18/output/figs

# 5) 汇总报告要用的数字
python resnet18/scripts/extract_report_data.py --run resnet18/output/runs/pseudo_ep80 \
    --eval resnet18/output/eval --tag pseudo_ep80 --out resnet18/output/report_data.json
```

## 四、看 TensorBoard

训练过程中另开一个终端：

```bash
tensorboard --logdir resnet18/output/runs --port 6006 --bind_all
```

然后在 AutoDL 控制台把 **6006** 端口映射到本地，浏览器打开即可看到 loss / accuracy 曲线。
（也可以直接看 `resnet18/output/figs/fig_curves2.png`，它是从事件文件离线画的，不依赖 tensorboard。）

## 五、产物清单

| 路径 | 内容 |
| --- | --- |
| `resnet18/output/logs/train_<tag>_<时间>.log` | **完整训练日志**（每 epoch 的 loss、正确率、α；含环境抬头） |
| `resnet18/output/logs/eval_<tag>_<时间>.log` | 评估日志（正确率、每类召回率） |
| `resnet18/output/runs/pseudo_ep150/` | TensorBoard 事件文件（loss、正确率、α 曲线） |
| `resnet18/output/ckpt_pseudo_ep150/model_best.pth` | 测试集最优权重 |
| `resnet18/output/ckpt_pseudo_ep150/model_epoch_*.pth` | 每 10 epoch 的中间权重 |
| `resnet18/output/eval/pseudo_ep150_metrics.json` | 正确率、混淆矩阵、每类指标 |
| `resnet18/output/eval/pseudo_ep150_preds.npz` | 预测明细（画图用） |
| `resnet18/output/figs/fig_curves2.png` | 损失与正确率曲线 |
| `resnet18/output/figs/fig_row.png` | 混淆矩阵 + 预测样例 |
| `resnet18/output/report_data.json` | 报告引用的全部数字 |

### 关于训练日志

日志**同时**打印到屏幕和写入文件，用的是行缓冲，所以：

- 训练中想跟踪进度：`tail -f resnet18/output/logs/train_pseudo_ep150_*.log`
- Ctrl+C 或进程被 kill，已写出的内容不会丢（不会因为管道缓冲丢尾巴）
- 抬头记录了运行时间、主机、Python/torch/CUDA 版本、GPU 型号、完整命令行，
  报告里"实验环境"一节可以直接抄
- 每个 epoch 有一行 `>>>[train]loss` / `>>>[test]loss`，含 labeled/unlabeled 分解和 α

不想写文件时加 `--no-log`。自定义目录用 `--logdir /root/autodl-tmp/logs`。

## 六、Linux 上的提速要点（4090 / A100 都适用）

这些开关都已接好，改命令行即可，不需要动代码：

| 开关 | 默认 | 作用 | 实测 |
| --- | --- | --- | --- |
| `--amp 1` | 开 | 混合精度 | **1.83×**，这是最大的一笔 |
| `--epochs 80` | 150 | 少跑 70 个 epoch | **省 47% 机时**，正确率只差 <1 个百分点 |
| `--workers 2` | 4 | 少开两个 worker 进程 | 本实验数据管线余量极大，workers=0 都够 |
| `--threads 2` | 0（自动 24） | 主进程 torch 线程数 | 容器里 24 线程会和 worker 抢核 |
| `--eval-freq 2` | 1 | 隔 epoch 测测试集 | 测试占一个 epoch 的 11%，隔一次省 5.5% |
| `--channels-last 1` | 关 | NHWC 内存格式 | **反而慢 2.8×，别开**（见下） |
| `--compile 1` | 关 | torch.compile | Linux 有 Triton，可试；首次要付编译时间 |
| `--tf32 1` | 关 | matmul 用 TF32 | 略快，数值有极小差异；卷积的 TF32 默认已开 |
| `--resume <dir>` | 空 | 断点续训 | AutoDL 按小时计费，断连不白跑 |

### 为什么 channels_last 反而更慢

32×32 的输入太小，cuDNN 的 NHWC kernel 在这个尺寸上拿不到 tensor core 的收益，
每层还要多做一次隐式重排。本机 RTX 4060 Laptop（同为 Ada，sm_89）实测：

```
bs128 NCHW AMP   108.49 ms/step   1.00x   ← 当前
bs128 NHWC AMP   305.56 ms/step   0.36x   ← 慢 2.8 倍
```

4090 也是 sm_89，结论大概率一致。这个开关留着是为了别的模型/别的输入尺寸可以验证，
本实验**保持默认关闭**。

### 为什么不用加大 batch

bs 从 128 加到 256，吞吐 1180 → 1205 img/s，几乎不动。说明单卡已经算力饱和，
加大 batch 只是把每个 step 拉长，总时间不变，显存还多吃一倍。

### 断点续训

```bash
# 训练中断后（SSH 掉了、实例被回收）
python resnet18/scripts/run_cifar10_pseudo.py --mode pseudo --epochs 80 \
    --tag pseudo_ep80 --resume resnet18/output/ckpt_pseudo_ep80
```

`--resume` 指向目录时自动取里面 epoch 最大的那个；优化器动量和 best acc 一起恢复，
余弦退火的步数也会对齐，所以续训后的曲线和一口气跑完是一致的。

### 别忘了让进程别被 SSH 断开带走

```bash
# 方式一：nohup（最简单）
nohup python resnet18/scripts/run_cifar10_pseudo.py --mode pseudo --epochs 80 --tag pseudo_ep80 \
    > /dev/null 2>&1 &
tail -f resnet18/output/logs/train_pseudo_ep80_*.log     # 日志已经在文件里，不用重定向

# 方式二：tmux（推荐，能随时回去看）
tmux new -s train
python resnet18/scripts/run_cifar10_pseudo.py --mode pseudo --epochs 80 --tag pseudo_ep80
# Ctrl+B 然后 D 脱离；tmux attach -t train 回去
```

**注意 `run_all.sh` 是一次性跑完所有步骤的脚本，中途断了要从训练那步手动重来**，
所以长跑建议用上面两种方式单独起训练，跑完再手动执行评估/出图。

## 七、其他实验模式

```bash
# 纯监督基线：只用 4000 张带标签（等价于 α 恒为 0 的对照）
python resnet18/scripts/run_cifar10_pseudo.py --mode supervised --epochs 150 --tag sup_ep150

# 全监督上界：50000 张全部带标签
python resnet18/scripts/run_cifar10_pseudo.py --mode full --epochs 150 --tag full_ep150
```

## 八、常见问题

- **`ModuleNotFoundError: tensorboardX`**：`pip install tensorboardX` 即可，纯 Python 包，
  Ubuntu 上不需要编译、不需要 CUDA 工具链。`run_all.sh` 已经会自动检测并安装。
  也可以改用 `pip install tensorboard`，代码会回退到 `torch.utils.tensorboard`。
  **两者都没有时训练仍能跑完，但不会写事件文件 —— 报告要的 loss 曲线就没了，务必装上。**
- **`CUDA capability sm_120 is not compatible`**：torch 版本太旧，装新 torch：
  `pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision`。
  本包基于 torch 2.8 / CUDA 12.8 镜像，自带的就是 cu128 版本，正常不会遇到。
- **显存不够**：`--batch-size` 在 `resnet18/scripts/run_cifar10_pseudo.py` 的 `build_args()` 里，
  改 `batch = 128` 为 `64` 即可（同时 `labeled = batch // 2`）。
- **`DataLoader worker (pid xxx) is killed by signal: Bus error`**：
  共享内存不够，`--workers 0` 或 `--workers 1` 即可（本实验数据管线余量很大，不影响速度）。
- **想更快跑完**：`--arch lenet --epochs 150`，LeNet 只有 6.2 万参数，单 epoch 约 3 秒。
- **数据重新解包**：删掉 `data-local/cache/*.npz` 让它重建（缓存是内存数组，重建约 2 分钟）。
'''

REQUIREMENTS = '''torch>=2.4
torchvision
numpy
pillow
matplotlib
tensorboardX>=2.6
'''


def copy_files():
    if os.path.exists(STAGE):
        shutil.rmtree(STAGE)
    os.makedirs(STAGE, exist_ok=True)
    for rel in FILES:
        src = os.path.join(ROOT, rel.replace('/', os.sep))
        if not os.path.exists(src):
            print('[warn] 缺文件，跳过:', rel)
            continue
        dst = os.path.join(STAGE, rel.replace('/', os.sep))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    # 运行命令清单放在项目根，一进目录就能看到
    cmd_doc = os.path.join(ROOT, 'resnet18/scripts', 'RUN_COMMANDS.md')
    if os.path.exists(cmd_doc):
        shutil.copy2(cmd_doc, os.path.join(STAGE, 'RUN_COMMANDS.md'))
    else:
        print('[warn] 缺 resnet18/scripts/RUN_COMMANDS.md，包里不会有命令清单')
    # 报告用的出图脚本依赖 _lab 作为包被 import
    init = os.path.join(STAGE, 'resnet18/scripts', '__init__.py')
    if not os.path.exists(init):
        open(init, 'w').close()


def copy_data():
    src = os.path.join(ROOT, 'data-local', 'raw', 'cifar-10-python', 'cifar-10-batches-py')
    dst = os.path.join(STAGE, 'cifar-10-python', 'cifar-10-batches-py')
    if not os.path.isdir(src):
        print('[warn] 找不到 CIFAR-10 原始数据:', src)
        return 0
    os.makedirs(dst, exist_ok=True)
    total = 0
    for fn in sorted(os.listdir(src)):
        sp = os.path.join(src, fn)
        if os.path.isfile(sp):
            shutil.copy2(sp, os.path.join(dst, fn))
            total += os.path.getsize(sp)
    print('  数据 {} 个文件, {:.0f} MB'.format(
        len(os.listdir(dst)), total / 1e6))
    return total


def write_scripts():
    with open(os.path.join(STAGE, 'README_AUTODL.md'), 'w', encoding='utf-8') as f:
        f.write(README)
    with open(os.path.join(STAGE, 'requirements.txt'), 'w', encoding='utf-8') as f:
        f.write(REQUIREMENTS)

    # run_all.sh —— LF 换行，直接 bash 执行
    sh = r'''#!/usr/bin/env bash
# CIFAR-10 半监督学习实验（Pseudo-Label）一键脚本
# 用法: bash run_all.sh [epochs] [arch]
#   默认 80 epoch（150 epoch 的后 70 个只涨不到 1 个百分点，机时不划算）
#   想跑满就: bash run_all.sh 150
# 可用环境变量：WORKERS=2 THREADS=2 PYTHON=python3
set -e
cd "$(dirname "$0")"

EPOCHS=${1:-80}
ARCH=${2:-resnet18}
TAG="pseudo_ep${EPOCHS}"
DATA="data-local/images/cifar/cifar10/by-image"
PY=${PYTHON:-python}
WORKERS=${WORKERS:-2}
THREADS=${THREADS:-2}

echo "=============================================================="
echo " CIFAR-10 Pseudo-Label   epochs=$EPOCHS  arch=$ARCH"
echo " workers=$WORKERS  threads=$THREADS  amp=1"
echo "=============================================================="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo ""
echo "[0/5] 环境自检"
# tensorboardX 是纯 Python 包，pip 直接装；缺了就拿不到 loss 曲线（报告 6 分项）
if ! $PY -c "import tensorboardX" >/dev/null 2>&1; then
    echo "  未检测到 tensorboardX，正在安装 ..."
    $PY -m pip install -q tensorboardX || {
        echo "  安装失败，尝试用 torch 自带的 tensorboard ..."
        $PY -m pip install -q tensorboard || true
    }
fi
$PY -c "import tensorboardX; print('  tensorboardX', tensorboardX.__version__)" 2>/dev/null \
    || $PY -c "import tensorboard; print('  tensorboard', tensorboard.__version__)" 2>/dev/null \
    || echo "  [warn] 日志后端仍不可用，训练能跑但不会有曲线"

$PY check_env.py || { echo "自检未通过，请先解决上面的阻塞项"; exit 1; }

echo ""
echo "[1/5] 解包 CIFAR-10"
if [ -d "$DATA/train+val" ] && [ "$(ls -1 "$DATA/train+val" | wc -l)" -gt 0 ]; then
    echo "  已存在，跳过解包"
else
    $PY resnet18/scripts/unpack_local.py
fi

echo ""
echo "[2/5] 训练 $EPOCHS epoch"
echo "  日志将写入 resnet18/output/logs/train_${TAG}_<时间戳>.log（同时打印到屏幕）"
echo "  训练中想跟踪进度：另开终端 tail -f resnet18/output/logs/train_${TAG}_*.log"
$PY resnet18/scripts/run_cifar10_pseudo.py --mode pseudo --epochs "$EPOCHS" --arch "$ARCH" \
    --tag "$TAG" --datadir "$DATA" \
    --workers "$WORKERS" --threads "$THREADS" --amp 1 --eval-freq 1

echo ""
echo "[3/5] 测试集评估"
$PY resnet18/scripts/evaluate.py "resnet18/output/ckpt_${TAG}/model_best.pth" \
    --arch "$ARCH" --datadir "$DATA" --tag "$TAG"

echo ""
echo "[4/5] 出图"
# Linux 服务器（AutoDL 等）默认一个中文字体都没有，缺字体时图里中文会变成
# 空白方块（findfont / Glyph missing 警告）。先试着补一个免费中文字体。
if ! fc-list 2>/dev/null | grep -qiE "wenquanyi|noto.*cjk|source han"; then
    echo "  未检测到中文字体，尝试安装 fonts-wqy-zenhei ..."
    (apt-get install -y -qq fonts-wqy-zenhei >/dev/null 2>&1 \
        || sudo apt-get install -y -qq fonts-wqy-zenhei >/dev/null 2>&1 \
        || pip install -q fonts-wqy-zenhei 2>/dev/null) || true
    rm -rf ~/.cache/matplotlib
fi
$PY resnet18/scripts/make_report_figs.py --run "resnet18/output/runs/${TAG}" --eval resnet18/output/eval \
    --tag "$TAG" --out resnet18/output/figs

echo ""
echo "[5/5] 汇总报告数据"
$PY resnet18/scripts/extract_report_data.py --run "resnet18/output/runs/${TAG}" --eval resnet18/output/eval \
    --tag "$TAG" --out resnet18/output/report_data.json

echo ""
echo "=============================================================="
echo " 全部完成。产物："
echo "   训练日志 resnet18/output/logs/train_${TAG}_*.log"
echo "   评估日志 resnet18/output/logs/eval_${TAG}_*.log"
echo "   曲线图   resnet18/output/figs/fig_curves2.png"
echo "   混淆矩阵 resnet18/output/figs/fig_row.png"
echo "   评估指标 resnet18/output/eval/${TAG}_metrics.json"
echo "   报告数据 resnet18/output/report_data.json"
echo "=============================================================="
'''
    p = os.path.join(STAGE, 'run_all.sh')
    with open(p, 'w', encoding='utf-8', newline='\n') as f:
        f.write(sh)
    os.chmod(p, 0o755)

    chk = r'''#!coding:utf-8
"""跨平台环境自检：缺什么直接说，别等到训练跑一半才崩。"""
import importlib
import os
import shutil
import sys

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

OK, BAD = '[ OK ]', '[FAIL]'
blockers = []


def line(tag, msg):
    print('{} {}'.format(tag, msg))
    if tag == BAD:
        blockers.append(msg)


def main():
    print('=' * 62)
    line(OK if sys.version_info >= (3, 8) else BAD,
         'Python {}'.format(sys.version.split()[0]))
    line(OK if 'conda' in sys.prefix.lower() or 'venv' in sys.prefix.lower()
         or hasattr(sys, 'real_prefix') else OK, '解释器 {}'.format(sys.prefix))

    for mod, need in (('torch', True), ('torchvision', True), ('numpy', True),
                      ('PIL', True), ('matplotlib', True),
                      ('tensorboardX', False)):
        try:
            m = importlib.import_module(mod)
            line(OK, '{} {}'.format(mod, getattr(m, '__version__', '?')))
        except Exception:
            if need:
                line(BAD, '缺少 {}（pip install {}）'.format(mod, mod))
            else:
                line(OK, '{} 未安装，将回退到 torch.utils.tensorboard'.format(mod))

    import torch
    line(OK if torch.cuda.is_available() else BAD,
         'CUDA 可用: {}'.format(torch.cuda.get_device_name(0)
                              if torch.cuda.is_available() else '否'))
    if torch.cuda.is_available():
        try:
            x = torch.randn(64, 3, 32, 32, device='cuda')
            import torch.nn as nn
            c = nn.Conv2d(3, 16, 3, padding=1).cuda()
            y = c(x)
            y.sum().backward()
            line(OK, 'GPU 前向反向通过  sm_{}  显存 {:.0f} MiB'.format(
                torch.cuda.get_device_capability(0)[0] * 10
                + torch.cuda.get_device_capability(0)[1],
                torch.cuda.get_device_properties(0).total_memory / 2 ** 20))
        except Exception as e:
            line(BAD, 'GPU 前向反向失败: {}'.format(e))

    root = os.path.dirname(os.path.abspath(__file__))
    need_files = ['main.py', 'util/Trainer.py', 'util/fastdata.py',
                  'architectures/arch.py', 'resnet18/scripts/run_cifar10_pseudo.py',
                  'data-local/labels/cifar10/4000_balanced_labels/10.txt']
    miss = [f for f in need_files if not os.path.exists(os.path.join(root, f))]
    line(OK if not miss else BAD,
         '代码与标签文件{}'.format('齐全' if not miss else ' 缺: ' + ', '.join(miss)))

    raw = os.path.join(root, 'cifar-10-python', 'cifar-10-batches-py')
    line(OK if os.path.isdir(raw) else BAD,
         'CIFAR-10 原始数据 {}'.format(raw if os.path.isdir(raw) else '缺失'))

    n = 0
    lp = os.path.join(root, 'data-local/labels/cifar10/4000_balanced_labels/10.txt')
    if os.path.exists(lp):
        with open(lp) as f:
            n = sum(1 for _ in f)
    line(OK if n == 4000 else BAD, '带标签子集 {} 行（应为 4000）'.format(n))

    free = shutil.disk_usage(root).free / 2 ** 30
    line(OK if free > 5 else BAD, '磁盘剩余 {:.1f} GB'.format(free))

    print('=' * 62)
    if blockers:
        print('有 {} 个阻塞项，请先解决'.format(len(blockers)))
        return 1
    print('环境就绪')
    return 0


if __name__ == '__main__':
    sys.exit(main())
'''
    with open(os.path.join(STAGE, 'check_env.py'), 'w', encoding='utf-8',
              newline='\n') as f:
        f.write(chk)


def zip_dir(out_zip):
    if os.path.exists(out_zip):
        os.remove(out_zip)
    n = 0
    with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for dirpath, _, files in os.walk(STAGE):
            for fn in files:
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, DIST)
                z.write(full, rel)
                n += 1
    print('打包 {} 个文件 -> {} ({:.0f} MB)'.format(
        n, out_zip, os.path.getsize(out_zip) / 1e6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-data', action='store_true', help='不打包 CIFAR-10 原始数据')
    ap.add_argument('--zip', action='store_true',
                    help='额外压成 zip（默认只生成文件夹，直接传目录即可）')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    os.makedirs(DIST, exist_ok=True)
    print('1) 复制代码')
    copy_files()
    print('2) 复制数据')
    if a.no_data:
        print('  跳过（--no-data）')
    else:
        copy_data()
    print('3) 写脚本与说明')
    write_scripts()

    if not a.zip:
        n = sum(len(fs) for _, _, fs in os.walk(STAGE))
        size = sum(os.path.getsize(os.path.join(dp, fn))
                   for dp, _, fs in os.walk(STAGE) for fn in fs)
        print('完成（文件夹，未压缩）: {}'.format(STAGE))
        print('  {} 个文件, {:.0f} MB'.format(n, size / 1e6))
        print('  直接把这个文件夹传上去即可；想压小一点可以自己 tar czf')
        return

    out = a.out or os.path.join(DIST, 'pseudo_label_autodl.zip')
    print('4) 压缩')
    zip_dir(out)
    print('完成:', out)


if __name__ == '__main__':
    main()
