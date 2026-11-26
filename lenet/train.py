#!coding:utf-8
"""LeNet 半监督实验训练入口（Pseudo-Label）。

三条命令对应报告里的三组对照：

    # 主实验：4000 张带标签 + 46000 张无标签
    python train.py --mode pseudo --epochs 80 --tag lenet_pseudo_ep80

    # 对照 1：纯监督基线，只用 4000 张带标签（等价于 alpha 恒为 0）
    python train.py --mode supervised --epochs 80 --tag lenet_sup_ep80

    # 对照 2：全监督上界，50000 张全部带标签
    python train.py --mode full --epochs 80 --tag lenet_full_ep80

默认模型是 lenet_cifar（1.14M 参数）；想跑原版 LeNet-5 用 --model lenet5。
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import torch

from core import common
from core.logutil import setup_log, log_header, close_log
from core.trainer import PseudoLabelTrainer, find_resume_ckpt
from core.data import ArrayFolder
from models.lenet import MODELS, DEFAULT_MODEL

try:                                    # 优先 torch 自带的那份
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    try:
        from tensorboardX import SummaryWriter
    except ImportError:
        SummaryWriter = None
        print('[warn] 未安装 tensorboardX / tensorboard，本次不写曲线')


HERE = os.path.dirname(os.path.abspath(__file__))


class _NullWriter(object):
    """什么都不做的 writer，训练照跑，只是没有曲线。"""
    def add_scalar(self, *a, **kw):
        pass

    def flush(self):
        pass

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def make_writer(logdir):
    """建 SummaryWriter，兼容两种实现。

    torch.utils.tensorboard 的参数叫 log_dir，tensorboardX 的叫 logdir；
    而且 tensorboardX 内部用 multiprocessing.Queue，在受限环境下会直接
    PermissionError，所以这里兜一层，失败就退化成空壳。
    """
    if SummaryWriter is None:
        return _NullWriter()
    for kw in ('log_dir', 'logdir'):
        try:
            return SummaryWriter(**{kw: logdir})
        except TypeError:               # 参数名不对，换下一个
            continue
        except Exception as e:          # noqa: BLE001 - 权限之类都可能
            print('[warn] SummaryWriter 建不起来，本次不写曲线:', e)
            break
    return _NullWriter()


def make_full_labels(datadir, npz_dir=None):
    """生成"全训练集都算有标签"的标签文件（train+val 的 50000 张）。

    不能直接列目录：by-image 目录可能只剩占位文件，真实数据在 npz 里。
    所以这里走 ArrayFolder，它自己会决定从 png 还是 npz 读。
    """
    out = os.path.join(common.REPO, 'data-local', 'labels', 'cifar10_full', 'all.txt')
    if os.path.exists(out):
        return out
    ds = ArrayFolder(os.path.join(datadir, 'train+val'), train=True,
                     cache_dir=os.path.join(HERE, 'cache'), npz_dir=npz_dir)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        for i in range(len(ds)):
            f.write('{} {}\n'.format(ds.names[i], ds.classes[int(ds.y[i])]))
    print('wrote', out, '({} 行)'.format(len(ds)))
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='LeNet + Pseudo-Label 半监督训练')
    p.add_argument('--mode', default='pseudo', choices=['pseudo', 'supervised', 'full'],
                   help='pseudo=4000标签+伪标签；supervised=只用4000标签；full=50000标签上界')
    p.add_argument('--model', default=DEFAULT_MODEL, choices=sorted(MODELS),
                   help='lenet_cifar=LeNet+BN+加宽(1.14M)；lenet_cifar_small=窄一半(0.29M)；'
                        'lenet5=原版 LeNet-5(62k)')
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--labeled-batch-size', type=int, default=0,
                   help='0=自动（pseudo 模式取 batch/2，其余模式整批有标签）')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=5e-4)
    p.add_argument('--optim', default='adam', choices=['adam', 'sgd'])
    p.add_argument('--t1', type=int, default=30, help='伪标签权重开始上升的 epoch')
    p.add_argument('--t2', type=int, default=100, help='伪标签权重到顶的 epoch')
    p.add_argument('--af', type=float, default=0.3, help='无标签损失的最大权重')
    p.add_argument('--datadir', default=None,
                   help='CIFAR-10 的 by-image 目录，默认自动找（本目录 data/ 或仓库 data-local/）')
    p.add_argument('--npz-dir', default=None,
                   help='已缓存的 cifar10_{train,test}.npz 所在目录，默认自动找')
    p.add_argument('--labels', default=None, help='标签文件，默认 4000_balanced_labels/10.txt')
    p.add_argument('--tag', default=None, help='运行名，决定 runs/<tag> 和 ckpt/<tag>')
    p.add_argument('--out', default=os.path.join(HERE, 'output'),
                   help='输出根目录（runs/、ckpt/、logs/ 都在它下面）')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--threads', type=int, default=0,
                   help='主进程 torch 线程数，0=自动（取 min(4, 核数)）')
    p.add_argument('--amp', type=int, default=1, help='1=混合精度（CUDA 上约 1.8 倍提速）')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--eval-freq', type=int, default=1, help='每 N 个 epoch 测一次测试集')
    p.add_argument('--save-freq', type=int, default=10, help='每 N 个 epoch 存一次，0 关闭')
    p.add_argument('--resume', default='', help='从 checkpoint 文件或目录续训')
    p.add_argument('--print-freq', type=int, default=100)
    p.add_argument('--no-log', action='store_true', help='不写日志文件，只打印到控制台')
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    torch.backends.cudnn.benchmark = True
    common.set_seed(a.seed)

    # torch 默认按物理核数开 OpenMP 线程，32 核机器上就是 32 个线程。
    # 但 LeNet 这种小模型每个 batch 的计算量很小，线程之间抢锁的开销比计算还大，
    # 而且 workers=0 时数据增强也在这个进程里跑，开满线程会直接把 CPU 打满。
    # 小模型 + 小图，4 个线程足够喂满 GPU。
    n_threads = a.threads if a.threads > 0 else min(4, os.cpu_count() or 1)
    torch.set_num_threads(n_threads)
    print('torch threads:', n_threads)

    datadir, npz_dir = common.resolve_data(a.datadir, a.npz_dir)
    a.datadir = datadir
    print('data dir:', datadir or '(无)', ' npz dir:', npz_dir or '(无)')

    labeled_bs = a.labeled_batch_size or (
        a.batch_size // 2 if a.mode == 'pseudo' else a.batch_size)

    tag = a.tag or '{}_ep{}_{}'.format(a.mode, a.epochs, a.model)
    runs_dir = os.path.join(a.out, 'runs', tag)
    ckpt_dir = os.path.join(a.out, 'ckpt', tag)
    os.makedirs(runs_dir, exist_ok=True)

    labels_file = a.labels
    if a.mode == 'full' and not labels_file:
        labels_file = make_full_labels(a.datadir, npz_dir)
    labels_file = common.resolve_labels(labels_file)

    log_file = None
    if not a.no_log:
        log_file = setup_log(tag=tag, prefix='train', logdir=os.path.join(a.out, 'logs'))

    try:
        log_header({
            'mode': a.mode, 'model': a.model, 'epochs': a.epochs,
            'batch': a.batch_size, 'labeled': labeled_bs, 'lr': a.lr,
            'T1/T2/af': '{}/{}/{}'.format(a.t1, a.t2, a.af),
            'labels': labels_file, 'datadir': a.datadir,
            'tensorboard': runs_dir, 'checkpoint': ckpt_dir,
            'amp': bool(a.amp), 'workers': a.workers, 'seed': a.seed,
            'resume': a.resume or '(从头训练)',
        })

        train_loader, eval_loader, trainset = common.build_loaders(
            a.datadir, labels_file, a.batch_size, labeled_bs, workers=a.workers,
            cache_dir=os.path.join(HERE, 'cache'), npz_dir=npz_dir, seed=a.seed)
        num_classes = len(trainset.classes)

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        net = MODELS[a.model](num_classes).to(device)
        print('device:', device, ' model:', a.model,
              ' params: {:,}'.format(sum(p.numel() for p in net.parameters())))
        print('batch: {} (labeled {})  train batches/epoch: {}'.format(
            a.batch_size, labeled_bs, len(train_loader)))

        criterion = common.build_loss_fn()
        optimizer = common.build_optimizer(net.parameters(), a.lr, a.weight_decay, a.optim)
        scheduler = common.build_scheduler(optimizer, a.epochs)

        with make_writer(runs_dir) as writer:
            trainer = PseudoLabelTrainer(
                net, optimizer, criterion, device, labeled_bs,
                t1=a.t1, t2=a.t2, af=a.af, writer=writer,
                save_dir=ckpt_dir, save_freq=a.save_freq, amp=bool(a.amp))

            start_epoch = 0
            path = find_resume_ckpt(a.resume)
            if path:
                try:
                    start_epoch = trainer.load(path) + 1
                    if scheduler is not None:      # 余弦退火按总 epoch 算，先对齐步数
                        for _ in range(start_epoch):
                            scheduler.step()
                except Exception as e:
                    print('[warn] resume 失败，从头训练:', e)
                    start_epoch = 0

            best = trainer.loop(a.epochs, train_loader, eval_loader, scheduler=scheduler,
                                print_freq=a.print_freq, start_epoch=start_epoch,
                                eval_freq=a.eval_freq)

        print('\n完成。best test acc {:.3%}'.format(best))
        print('曲线 :', runs_dir)
        print('权重 :', os.path.join(ckpt_dir, 'model_best.pth'))
        return 0
    except KeyboardInterrupt:
        print('\n[中断] 已保存的 checkpoint 仍可继续训练。')
        raise
    finally:
        if log_file:
            print('日志已写入:', log_file)
            close_log()


if __name__ == '__main__':
    sys.exit(main())
