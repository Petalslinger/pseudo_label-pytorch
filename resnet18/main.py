#!coding:utf-8
import os

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim import lr_scheduler
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

import torchvision
import torchvision.transforms as transforms

try:                                    # 优先 tensorboardX
    from tensorboardX import SummaryWriter
except ImportError:
    try:                                # 退到 torch 自带
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:                 # 都没有：写个空壳，训练照跑
        class SummaryWriter(object):
            def __init__(self, *a, **kw):
                print('[warn] 未安装 tensorboardX / tensorboard，本次不写日志')

            def add_scalar(self, *a, **kw):
                pass

            add_graph = add_scalar

            def flush(self):
                pass

            def close(self):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

from util import datasets, Trainer
from architectures.arch import arch

from util.datasets import NO_LABEL


def _worker_init(worker_id):
    """DataLoader 子进程初始化。

    Linux 上 DataLoader 用 fork 起子进程，子进程会**继承父进程的 torch 线程数**。
    32 核机器上父进程默认 24 线程，4 个 worker 就是 96 个 OpenMP 线程抢 32 个核，
    上下文切换会把主进程的 kernel launch 也拖慢，GPU 因此出现空转间隙。
    本实验的增强只作用在 32x32x3 的小张量上，多线程拿不到收益，限制成 1 是净赚。
    """
    import torch as _t
    n = int(os.environ.get('PSEUDO_WORKER_THREADS', '1'))
    if n > 0:
        _t.set_num_threads(n)


def create_data_loaders(train_transform,
                        eval_transform,
                        datadir,
                        config):
    from util.fastdata import ArrayFolder
    traindir = os.path.join(datadir, config.train_subdir)
    trainset = ArrayFolder(traindir, train=True)
    if config.labels:
        with open(config.labels) as f:
            labels = dict(line.split(' ') for line in f.read().splitlines())
        labeled_idxs, unlabeled_idxs = datasets.relabel_dataset(trainset, labels)
        assert len(trainset.imgs) == len(labeled_idxs) + len(unlabeled_idxs)
        print('labeled: {}  unlabeled: {}'.format(len(labeled_idxs), len(unlabeled_idxs)))
    if config.labeled_batch_size < config.batch_size:
        assert len(unlabeled_idxs) > 0
        batch_sampler = datasets.TwoStreamBatchSampler(
            unlabeled_idxs, labeled_idxs, config.batch_size, config.labeled_batch_size)
    else:
        sampler = SubsetRandomSampler(labeled_idxs)
        batch_sampler = BatchSampler(sampler, config.batch_size, drop_last=True)
    train_loader = torch.utils.data.DataLoader(trainset,
                                               batch_sampler=batch_sampler,
                                               num_workers=config.workers,
                                               pin_memory=True,
                                               persistent_workers=config.workers > 0,
                                               worker_init_fn=(_worker_init
                                                               if config.workers > 0 else None),
                                               prefetch_factor=(getattr(config, 'prefetch', 2)
                                                                if config.workers > 0 else None))

    evaldir = os.path.join(datadir, config.eval_subdir)
    evalset = ArrayFolder(evaldir, train=False)
    eval_loader = torch.utils.data.DataLoader(evalset,
                                              batch_size=config.batch_size,
                                              shuffle=False,
                                              num_workers=config.workers,
                                              pin_memory=True,
                                              persistent_workers=config.workers > 0,
                                              worker_init_fn=(_worker_init
                                                              if config.workers > 0 else None),
                                              prefetch_factor=(getattr(config, 'prefetch', 2)
                                                               if config.workers > 0 else None),
                                              drop_last=False)
    return train_loader, eval_loader


def create_loss_fn(config):
    if config.loss == 'soft':
        # PyTorch >= 0.4.1：reduce=False 已被 reduction='none' 取代
        criterion = nn.CrossEntropyLoss(ignore_index=NO_LABEL, reduction='none')
    return criterion


def create_optim(params, config):
    if config.optim == 'sgd':
        optimizer = optim.SGD(params, config.lr,
                              momentum=config.momentum,
                              weight_decay=config.weight_decay,
                              nesterov=config.nesterov)
    elif config.optim == 'adam':
        optimizer = optim.Adam(params, config.lr)
    return optimizer


def create_lr_scheduler(optimizer, config):
    scheduler = None
    if config.lr_scheduler == 'cos':
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer,
                                                   T_max=config.epochs,
                                                   eta_min=config.min_lr)
    elif config.lr_scheduler == 'multistep':
        if config.steps != "":
            scheduler = lr_scheduler.MultiStepLR(optimizer,
                                                 milestones=config.steps,
                                                 gamma=config.gamma)
    return scheduler


def main(config):
    torch.backends.cudnn.benchmark = True

    # TF32：A100/4090 上张量核心跑 FP32 矩阵乘会降到 19 位精度，速度翻倍。
    # 卷积的 TF32 在新版 torch 里默认就开；matmul 需要显式打开。
    if bool(getattr(config, 'tf32', False)):
        torch.backends.cuda.matmul.allow_tf32 = True
        print('tf32: ON (matmul 用 TF32)')

    # 容器 / 共享 CPU 上，主进程开满 24 个线程会和 DataLoader worker 抢核，
    # 反而变慢。限制主进程线程数能明显改善（Linux 上 DataLoader 走 fork，
    # 子进程不会继承这个设置，所以只影响主进程）。
    nthreads = int(getattr(config, 'threads', 0) or 0)
    if nthreads > 0:
        torch.set_num_threads(nthreads)
        print('torch threads:', nthreads)

    tag = os.environ.get('TB_TAG') or '_{}_{}'.format(config.arch, config.dataset)
    logdir = os.path.join(os.environ.get('TB_DIR') or './runs', tag)
    os.makedirs(logdir, exist_ok=True)
    print('tensorboard logdir:', logdir)
    with SummaryWriter(logdir=logdir) as writer:
        dataset_config = datasets.cifar10() if config.dataset == 'cifar10' else datasets.cifar100()
        num_classes = dataset_config.pop('num_classes')
        train_loader, eval_loader = create_data_loaders(**dataset_config, config=config)

        net = arch[config.arch](num_classes)
        dummy_input = (torch.randn(2, 3, 32, 32),)
        try:
            writer.add_graph(net, dummy_input)
        except Exception as e:            # 新版 torch 的 tracing 与旧版 tensorboardX 可能不兼容
            print('[warn] add_graph skipped:', e)

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        criterion = create_loss_fn(config)
        if config.is_parallel and torch.cuda.device_count() > 1:
            net = torch.nn.DataParallel(net).to(device)
        else:
            device = 'cuda:{}'.format(config.gpu) if torch.cuda.is_available() else 'cpu'
            net = net.to(device)

        # channels_last: 把权重和输入都换成 NHWC 内存格式。Ampere/Ada 上
        # tensor core 对 NHWC 更友好，32x32 小图卷积实测能快 10~20%。
        # 只改内存布局，不改数值，所以不改变算法语义。
        use_cl = bool(getattr(config, 'channels_last', False))
        if use_cl:
            if device.startswith('cuda'):
                net = net.to(memory_format=torch.channels_last)
                print('channels_last: ON (NHWC)')
            else:
                use_cl = False
                print('[warn] channels_last 需要 CUDA，已忽略')
        # Trainer 也从 config 读，这里同步一份，避免两边判断不一致
        config.channels_last = use_cl

        # torch.compile: 融合算子减少 kernel launch 开销，小模型小图收益明显。
        # 需要 Triton（Linux 自带，Windows 需 triton-windows），失败就退回 eager。
        if bool(getattr(config, 'compile', False)):
            try:
                net = torch.compile(net)
                print('torch.compile: ON')
            except Exception as e:
                print('[warn] torch.compile 不可用，退回 eager:', e)

        print('device:', device, ' arch:', config.arch,
              ' batch:', config.batch_size, ' labeled batch:', config.labeled_batch_size)

        optimizer = create_optim(net.parameters(), config)
        scheduler = create_lr_scheduler(optimizer, config)

        save_dir = getattr(config, 'save_dir', None)
        trainer = Trainer.PseudoLabel(net, optimizer, criterion, device, config, writer,
                                      save_dir=save_dir,
                                      save_freq=getattr(config, 'save_freq', 0))

        # 续训：AutoDL 上按小时计费、SSH 会断，跑到一半重来最亏。
        # --resume 指向 checkpoint 文件或目录（目录则取里面最大的 epoch）。
        start_epoch = 0
        resume = getattr(config, 'resume', '') or ''
        if resume:
            path = resume
            if os.path.isdir(path):
                cands = [f for f in os.listdir(path)
                         if f.startswith('model_epoch_') and f.endswith('.pth')]
                if not cands:
                    print('[warn] 目录里没有 model_epoch_*.pth，从头训练:', path)
                    path = ''
                else:
                    path = os.path.join(path, max(
                        cands, key=lambda f: int(f[len('model_epoch_'):-len('.pth')])))
            if path:
                try:
                    start_epoch = trainer.load(path) + 1
                    # 余弦退火按总 epoch 算，续训时把 scheduler 对齐到已完成的步数
                    if scheduler is not None:
                        for _ in range(start_epoch):
                            scheduler.step()
                except Exception as e:
                    print('[warn] resume 失败，从头训练:', e)
                    start_epoch = 0

        trainer.loop(config.epochs, train_loader, eval_loader,
                     scheduler=scheduler, print_freq=config.print_freq,
                     start_epoch=start_epoch,
                     eval_freq=int(getattr(config, 'eval_freq', 1) or 1))
