#!coding:utf-8
"""CIFAR-10 半监督学习实验入口：Pseudo-Label（自训练伪标签）。

在仓库根目录下运行：

    # 半监督：4000 张带标签 + 46000 张无标签，150 epoch
    python resnet18/scripts/run_cifar10_pseudo.py --mode pseudo --epochs 150

    # 监督基线：只用 4000 张带标签
    python resnet18/scripts/run_cifar10_pseudo.py --mode supervised --epochs 150

    # 全监督上界：50000 张全部带标签
    python resnet18/scripts/run_cifar10_pseudo.py --mode full --epochs 150

TensorBoard 曲线：
    tensorboard --logdir resnet18/output/runs
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                                        # scripts/：logutil、make_figures 等
sys.path.insert(0, os.path.dirname(_HERE))                       # resnet18/：main.py util/ architectures/
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))      # 仓库根：data-local/

# 所有相对路径（data-local/、resnet18/output/）都按"在仓库根目录执行"写的；
# 脚本搬到 resnet18/scripts/ 之后，先把自己切到仓库根，命令行用法保持不变。
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(_REPO)

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import torch

import main as runner
from util.Config import parse_dict_args
from logutil import setup_log, log_header, close_log

LABELS = 'data-local/labels/cifar10/4000_balanced_labels/10.txt'
DEFAULT_DATA = 'data-local/images/cifar/cifar10/by-image'


def build_args(a):
    """与 experiments/cifar10_test.py 的 run() 等价：把 base_* 换算成实际参数。"""
    batch = 128
    if a.mode == 'pseudo':
        labeled = batch // 2       # 每个 batch：64 有标签 + 64 无标签
    else:
        labeled = batch            # 纯监督：整批都是有标签样本

    kwargs = dict(
        is_parallel=False,
        workers=a.workers,
        gpu=0,
        checkpoint_epochs=0,
        dataset='cifar10',
        batch_size=batch,
        labeled_batch_size=labeled,
        print_freq=a.print_freq,
        train_subdir='train+val',
        eval_subdir='test',
        arch=a.arch,
        loss='soft',
        optim='adam',
        epochs=a.epochs,
        lr=a.lr,
        momentum=0.9,
        weight_decay=5e-4,
        nesterov=True,
        lr_scheduler='cos',
        steps='100,150,200,250,300,350,400,450,480',
        gamma=0.5,
        min_lr=1e-4,
        t1=a.t1,
        t2=a.t2,
        af=a.af,
    )
    if a.mode == 'full':
        # 全部 50000 张都当有标签：用一个覆盖全训练集的标签文件
        kwargs['labels'] = make_full_labels()
    else:
        kwargs['labels'] = LABELS
    return kwargs


def make_full_labels():
    """生成“全训练集都算有标签”的标签文件（train+val 的 50000 张）。"""
    out = os.path.join('data-local', 'labels', 'cifar10_full', 'all.txt')
    if os.path.exists(out):
        return out
    root = os.path.join(DEFAULT_DATA, 'train+val')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        for cls in sorted(os.listdir(root)):
            d = os.path.join(root, cls)
            if not os.path.isdir(d):
                continue
            for fn in sorted(os.listdir(d)):
                if fn.endswith('.png'):
                    f.write('{} {}\n'.format(fn, cls))
    print('wrote', out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', default='pseudo', choices=['pseudo', 'supervised', 'full'],
                   help='pseudo=4000标签+伪标签；supervised=只用4000标签；full=50000标签上界')
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--arch', default='resnet18')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--t1', type=int, default=30, help='伪标签权重开始上升的 epoch')
    p.add_argument('--t2', type=int, default=100, help='伪标签权重到达 af 的 epoch')
    p.add_argument('--af', type=float, default=0.3, help='无标签损失的最大权重')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--print-freq', type=int, default=200)
    p.add_argument('--datadir', default=DEFAULT_DATA)
    p.add_argument('--tag', default=None, help='tensorboard 运行目录名')
    p.add_argument('--save-dir', default=None, help='checkpoint 输出目录')
    p.add_argument('--save-freq', type=int, default=10, help='每 N 个 epoch 存一次，0 关闭')
    p.add_argument('--amp', type=int, default=1, help='1=开启混合精度（更快）')
    p.add_argument('--channels-last', type=int, default=0,
                   help='1=NHWC 内存格式（32x32 小图实测反而慢 2.8 倍，别开）')
    p.add_argument('--compile', type=int, default=0,
                   help='1=torch.compile（Linux 有 Triton 可用，失败自动退回）')
    p.add_argument('--threads', type=int, default=0,
                   help='主进程 torch 线程数，0=自动；容器/共享 CPU 建议 1~4')
    p.add_argument('--prefetch', type=int, default=2,
                   help='每个 worker 预取 batch 数，默认 2')
    p.add_argument('--tf32', type=int, default=0,
                   help='1=matmul 用 TF32（略快，数值有极小差异）')
    p.add_argument('--resume', default='',
                   help='从 checkpoint 文件或目录续训（断连不白跑）')
    p.add_argument('--eval-freq', type=int, default=1,
                   help='每 N 个 epoch 测一次测试集（测试约占 11%% 时间）')
    p.add_argument('--logdir', default=None, help='日志目录，默认 resnet18/output/logs')
    p.add_argument('--tb-dir', default=os.path.join('resnet18', 'output', 'runs'),
                   help='TensorBoard 事件根目录')
    p.add_argument('--no-log', action='store_true', help='不写日志文件，只打印到控制台')
    a = p.parse_args()

    if a.datadir:
        os.environ['PSEUDO_DATA_DIR'] = a.datadir
        import util.datasets as ds
        ds.DEFAULT_DATADIR = a.datadir

    args = parse_dict_args(**build_args(a))
    tag = a.tag or '{}_ep{}_{}'.format(a.mode, a.epochs, a.arch)
    # 默认把 checkpoint 存到 resnet18/output/ckpt_<tag>/，与 README 里的评估命令对得上
    args.save_dir = a.save_dir or os.path.join('resnet18', 'output', 'ckpt_' + tag)
    args.save_freq = a.save_freq
    args.amp = bool(a.amp)
    args.channels_last = bool(a.channels_last)
    args.compile = bool(a.compile)
    args.threads = a.threads
    args.prefetch = a.prefetch
    args.tf32 = bool(a.tf32)
    args.resume = a.resume
    args.eval_freq = a.eval_freq
    os.environ['TB_TAG'] = tag
    os.environ['TB_DIR'] = a.tb_dir

    log_file = None
    if not a.no_log:
        log_file = setup_log(tag=tag, prefix='train', logdir=a.logdir)

    try:
        log_header({
            'mode': a.mode, 'epochs': a.epochs, 'arch': a.arch,
            'batch': args.batch_size, 'labeled': args.labeled_batch_size,
            'lr': a.lr, 'T1/T2/af': '{}/{}/{}'.format(a.t1, a.t2, a.af),
            'labels': args.labels, 'datadir': a.datadir,
            'tensorboard': os.path.join(a.tb_dir, tag),
            'checkpoint': args.save_dir,
            # 性能相关：报告里说明"为什么这么快"要有据可查
            'amp': args.amp, 'workers': a.workers, 'threads': a.threads or 'auto',
            'prefetch': a.prefetch, 'tf32': args.tf32,
            'channels_last': args.channels_last, 'compile': args.compile,
            'resume': a.resume or '(从头训练)',
        })
        print('=== mode={} epochs={} arch={} amp={} channels_last={} compile={} labels={} ==='.format(
            a.mode, a.epochs, a.arch, args.amp, args.channels_last, args.compile, args.labels))
        if a.resume:
            print('续训自:', a.resume)
        if torch.cuda.is_available():
            print('cuda:', torch.cuda.get_device_name(0))
        if log_file:
            print('日志文件:', log_file)
            print('（训练结束后日志仍保留在该路径，可直接查看或上传）')
        runner.main(args)
    except KeyboardInterrupt:
        print('\n[中断] 收到 Ctrl+C，已保存的 checkpoint 仍可用。')
        raise
    finally:
        if log_file:
            print('\n日志已写入:', log_file)
            close_log()


if __name__ == '__main__':
    main()
