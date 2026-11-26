#!coding:utf-8
"""训练 / 评估的公共部分：数据加载器、损失、优化器、学习率调度、随机种子。

train.py、evaluate.py、verify.py 三个入口都从这里拿，保证三者的数据增强、
归一化和优化器设置完全一致——否则评估结果和训练曲线对不上。
"""
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

from .data import (ArrayFolder, NO_LABEL, TwoStreamBatchSampler,
                   read_label_file, relabel_dataset)

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
NUM_CLASSES = 10
CLASSES_CN = ['飞机', '汽车', '鸟', '猫', '鹿', '狗', '蛙', '马', '船', '卡车']

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))       # lenet/
REPO = os.path.dirname(HERE)                                             # 仓库根目录


def resolve_data(datadir=None, npz_dir=None):
    """找 CIFAR-10 数据，返回 (datadir, npz_dir)。

    优先用调用方显式给的值，否则按顺序试：
        datadir: 仓库 data-local/images/cifar/cifar10/by-image
        npz_dir: 仓库 data-local/cache

    两个候选都保留：图片目录存在但为空（本机就是这样，图片已解包成 npz）时，
    ArrayFolder 会自动退到 npz。
    """
    if datadir is None:
        for c in (os.path.join(REPO, 'data-local', 'images', 'cifar', 'cifar10', 'by-image'),
                  os.path.join(HERE, 'data', 'cifar10', 'by-image')):
            if os.path.isdir(c):
                datadir = c
                break
    if npz_dir is None:
        for c in (os.path.join(REPO, 'data-local', 'cache'), os.path.join(HERE, 'cache')):
            if os.path.isdir(c):
                npz_dir = c
                break
    return datadir or '', npz_dir or ''


def resolve_labels(labels=None):
    """找 4000 张带标签的标签文件，返回路径。

    优先用显式传入的值，否则按顺序试：
        仓库 data-local/labels/cifar10/4000_balanced_labels/10.txt
        本目录 labels/cifar10/4000_balanced_labels/10.txt
    """
    if labels:
        return labels
    for c in (os.path.join(REPO, 'data-local', 'labels', 'cifar10',
                           '4000_balanced_labels', '10.txt'),
              os.path.join(HERE, 'labels', 'cifar10', '4000_balanced_labels', '10.txt')):
        if os.path.exists(c):
            return c
    raise FileNotFoundError(
        '找不到 4000 张带标签的标签文件，请用 --labels 指定')


def set_seed(seed):
    """固定随机种子，保证同参数两次跑出来的曲线可复现。"""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id):
    """DataLoader 子进程初始化。

    Linux 上 DataLoader 用 fork 起子进程，子进程会继承父进程的 torch 线程数。
    32 核机器上父进程默认 24 线程，4 个 worker 就是 96 个 OpenMP 线程抢 32 个核，
    上下文切换会把主进程的 kernel launch 也拖慢。本实验的增强只作用在 32x32x3
    的小张量上，多线程拿不到收益，限制成 1 是净赚。
    """
    n = int(os.environ.get('PSEUDO_WORKER_THREADS', '1'))
    if n > 0:
        torch.set_num_threads(n)


def _mp_available():
    """探测当前环境能不能建 multiprocessing 管道。

    DataLoader 的 worker 子进程靠 multiprocessing.Pipe 往主进程传 batch。
    Windows 上如果进程没有创建命名管道的权限（沙箱、受限 CI、某些安全软件），
    Pipe() 会直接抛 PermissionError [WinError 5]，而且是在第一个 batch 才炸。
    这里先探一次，开不了就退回单进程，训练照样能跑完，只是慢一点。
    """
    import multiprocessing as mp
    try:
        q = mp.Queue()
        q.close()
        q.join_thread()
        return True
    except Exception:                   # noqa: BLE001 - 权限/句柄耗尽都可能
        return False


def build_loaders(datadir, labels_file, batch_size, labeled_batch_size,
                  workers=2, cache_dir=None, npz_dir=None, seed=None, mode='pseudo'):
    """构造 (train_loader, eval_loader, trainset)。

    mode='pseudo'    : 有标签样本与无标签样本各占一半（TwoStreamBatchSampler）
    mode='supervised': 只用有标签样本，整批都是有标签的
    mode='full'      : 所有样本都当有标签（labels_file 应为全量标签文件）

    测试集固定不打乱，保证每次评估顺序一致。
    """
    if workers > 0 and not _mp_available():
        print('[warn] 当前环境不能开多进程（建管道被拒），退回 workers=0')
        workers = 0

    trainset = ArrayFolder(os.path.join(datadir, 'train+val'), train=True,
                           cache_dir=cache_dir, npz_dir=npz_dir)
    labels = read_label_file(labels_file)
    labeled_idxs, unlabeled_idxs = relabel_dataset(trainset, labels)
    assert len(trainset.imgs) == len(labeled_idxs) + len(unlabeled_idxs)
    print('data: 有标签 {}  无标签 {}'.format(len(labeled_idxs), len(unlabeled_idxs)))

    if labeled_batch_size < batch_size and len(unlabeled_idxs) > 0:
        batch_sampler = TwoStreamBatchSampler(
            unlabeled_idxs, labeled_idxs, batch_size, labeled_batch_size)
    else:
        batch_sampler = BatchSampler(
            SubsetRandomSampler(labeled_idxs), batch_size, drop_last=True)

    g = torch.Generator()
    if seed is not None:
        g.manual_seed(seed)
    train_loader = DataLoader(
        trainset, batch_sampler=batch_sampler, num_workers=workers, pin_memory=True,
        persistent_workers=workers > 0, worker_init_fn=(_worker_init if workers > 0 else None),
        prefetch_factor=(2 if workers > 0 else None), generator=g)

    evalset = ArrayFolder(os.path.join(datadir, 'test'), train=False,
                          cache_dir=cache_dir, npz_dir=npz_dir)
    eval_loader = DataLoader(
        evalset, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True,
        persistent_workers=workers > 0, worker_init_fn=(_worker_init if workers > 0 else None),
        prefetch_factor=(2 if workers > 0 else None), drop_last=False)
    return train_loader, eval_loader, trainset


def build_loss_fn():
    """带 ignore_index 的交叉熵：有标签样本算 CE，无标签样本的 -1 被忽略。"""
    return nn.CrossEntropyLoss(ignore_index=NO_LABEL, reduction='none')


def build_optimizer(params, lr=1e-3, weight_decay=5e-4, optim_name='adam'):
    if optim_name == 'adam':
        return optim.Adam(params, lr, weight_decay=weight_decay)
    return optim.SGD(params, lr, momentum=0.9, weight_decay=weight_decay, nesterov=True)


def build_scheduler(optimizer, epochs, name='cos', min_lr=1e-4):
    if name == 'cos':
        return lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)
    return None
