#!coding:utf-8
"""CIFAR-10 数据管线：常驻内存的数据集 + 双流 batch 采样。

为什么要自己写 Dataset 而不用 torchvision.ImageFolder：

    原始仓库用 ImageFolder 逐张 PIL 读盘，5 万张 32x32 小图每 epoch 都要重新
    解码，实测约 117 s/epoch，150 epoch 要 5 小时。把整个训练集一次性读成
    uint8 数组驻留内存、增强在张量上做之后，单 epoch 约 52 s（RTX 4060 Laptop），
    150 epoch 约 2 小时 10 分。数据增强的几何含义与 ImageFolder 版本一致：
    先反射填充 4 像素，再随机裁回 32x32，再加一次随机水平翻转。

两个类：

    ArrayFolder           内存版 ImageFolder，保留 imgs / class_to_idx 接口
    TwoStreamBatchSampler 每个 batch = 一半有标签 + 一半无标签（Pseudo-Label 官方做法）
"""
import itertools
import os

import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.data.sampler import Sampler

NO_LABEL = -1

# CIFAR-10 的通道统计量（5 万张训练图算出）
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)


# ------------------------------------------------------------ 内存版数据集
class ArrayFolder(Dataset):
    """把 CIFAR-10 读进内存（uint8），接口与原版 ImageFolder 保持一致。

    数据来源按顺序尝试：
        1. root 本身是 .npz 文件          -> 直接加载
        2. root 目录里有 png（ImageFolder 结构） -> 读盘并可选写缓存
        3. npz_dir 里有 cifar10_{train,test}.npz -> 直接加载（本机就是这个情况：
           图片已经解包成 npz，by-image 目录只剩占位文件）

    imgs 是 [(文件名, 标签), ...]，relabel_dataset 会就地改写里面的标签，
    所以 __getitem__ 必须读 self.imgs[index][1] 而不是另一份 self.y。
    """

    def __init__(self, root, train=True, cache_dir=None, npz_dir=None, force_reload=False):
        self.root = root
        self.train = train
        name = 'cifar10_' + ('train' if train else 'test')
        self.x, self.y, self.classes, self.names = _load_any(
            root, name, cache_dir, npz_dir, force_reload)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.imgs = [(self.names[i], int(self.y[i])) for i in range(len(self.y))]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        img = self.x[index]                                   # HWC uint8
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.)
        if self.train:
            t = random_translate_reflect(t, 4)
            if np.random.rand() < 0.5:
                t = torch.flip(t, dims=[2])
        t = (t - MEAN) / STD
        return t, int(self.imgs[index][1])


def random_translate_reflect(t, max_t):
    """等价于 RandomTranslateWithReflect：先反射填充，再随机裁回原尺寸。"""
    h, w = t.shape[-2], t.shape[-1]
    dx = int(np.random.randint(-max_t, max_t + 1))
    dy = int(np.random.randint(-max_t, max_t + 1))
    if max_t:
        t = torch.nn.functional.pad(t.unsqueeze(0), (max_t, max_t, max_t, max_t),
                                    mode='reflect').squeeze(0)
    top = max_t - dy
    left = max_t - dx
    return t[:, top:top + h, left:left + w]


def _load_any(root, name, cache_dir=None, npz_dir=None, force=False):
    """按 .npz 文件 -> 图片目录 -> 外部 npz 目录 的顺序取数据。"""
    if os.path.isfile(root) and root.endswith('.npz'):
        return _load_npz(root)
    if _has_images(root):
        return _load_folder(root, name, cache_dir, force)
    if npz_dir:
        cand = os.path.join(npz_dir, name + '.npz')
        if os.path.exists(cand):
            print('data: 从 npz 加载 {}'.format(cand))
            return _load_npz(cand)
    raise FileNotFoundError(
        '找不到数据：{} 里没有 png，也没有 {}.npz（可用 --npz-dir 指定缓存目录）'.format(
            root, name))


def _has_images(root):
    if not os.path.isdir(root):
        return False
    for d in os.listdir(root):
        p = os.path.join(root, d)
        if os.path.isdir(p):
            for f in os.listdir(p):
                if f.lower().endswith('.png'):
                    return True
    return False


def _load_npz(path):
    z = np.load(path, allow_pickle=True)
    return z['x'], z['y'], list(z['classes']), list(z['names'])


def _load_folder(root, cache_name, cache_dir=None, force=False):
    """读 root 下全部 png，返回 (uint8 [N,H,W,3], int64 labels, classes, names)。

    第一次读盘后写 npz 缓存，之后直接加载（5 万张约 162 MB，加载 1~2 秒）。
    """
    cache = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache = os.path.join(cache_dir, cache_name + '.npz')
        if os.path.exists(cache) and not force:
            print('data: 命中缓存 {}'.format(cache))
            return _load_npz(cache)

    from PIL import Image
    if not os.path.isdir(root):
        raise FileNotFoundError('数据目录不存在: {}'.format(root))
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    xs, ys, names = [], [], []
    for ci, c in enumerate(classes):
        d = os.path.join(root, c)
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith('.png'):
                continue
            img = np.asarray(Image.open(os.path.join(d, f)).convert('RGB'), dtype=np.uint8)
            xs.append(img)
            ys.append(ci)
            names.append(f)
    x = np.stack(xs)
    y = np.asarray(ys, dtype=np.int64)
    print('data: 读入 {} 张图 {}  -> {}'.format(len(y), x.shape, root))
    if cache:
        np.savez_compressed(cache, x=x, y=y, classes=np.array(classes, dtype=object),
                            names=np.array(names, dtype=object))
        print('data: 已缓存 -> {}'.format(cache))
    return x, y, classes, names


# ------------------------------------------------------------ 标签文件处理
def read_label_file(path):
    """读 `文件名 类别名` 两列的标签文件，返回 {文件名: 类别名}。"""
    with open(path, encoding='utf-8') as f:
        return dict(line.split() for line in f.read().splitlines() if line.strip())


def relabel_dataset(dataset, labels):
    """按标签文件把已标注样本的标签改写成类别下标，其余置为 NO_LABEL。

    返回 (labeled_idxs, unlabeled_idxs)。labels 会被就地删除已消费的键，
    用于检查标签文件里有没有对不上的文件名。
    """
    unlabeled_idxs = []
    for idx in range(len(dataset.imgs)):
        path, _ = dataset.imgs[idx]
        filename = os.path.basename(path)
        if filename in labels:
            dataset.imgs[idx] = path, dataset.class_to_idx[labels[filename]]
            del labels[filename]
        else:
            dataset.imgs[idx] = path, NO_LABEL
            unlabeled_idxs.append(idx)

    if len(labels) != 0:
        raise LookupError('标签文件里有 {} 个文件在训练集中找不到，例如 {}'.format(
            len(labels), ', '.join(list(labels.keys())[:5])))

    labeled_idxs = sorted(set(range(len(dataset.imgs))) - set(unlabeled_idxs))
    return labeled_idxs, unlabeled_idxs


# ------------------------------------------------------------ 双流 batch 采样
class TwoStreamBatchSampler(Sampler):
    """每个 batch = secondary_batch_size 个有标签样本 + 其余为无标签样本。

    与 Mean Teacher / Pseudo-Label 的官方实现一致：有标签部分每 epoch 只过一遍，
    无标签部分无限循环采样。
    """

    def __init__(self, primary_indices, secondary_indices, batch_size, secondary_batch_size):
        self.primary_indices = list(primary_indices)
        self.secondary_indices = list(secondary_indices)
        self.primary_batch_size = batch_size - secondary_batch_size
        self.secondary_batch_size = secondary_batch_size

        assert len(self.primary_indices) >= self.primary_batch_size > 0
        assert len(self.secondary_indices) >= self.secondary_batch_size > 0

    def __iter__(self):
        primary_iter = iterate_once(self.primary_indices)
        secondary_iter = iterate_eternally(self.secondary_indices)
        return (secondary_batch + primary_batch
                for primary_batch, secondary_batch
                in zip(grouper(primary_iter, self.primary_batch_size),
                       grouper(secondary_iter, self.secondary_batch_size)))

    def __len__(self):
        return len(self.primary_indices) // self.primary_batch_size


def iterate_once(indices):
    return np.random.permutation(indices)


def iterate_eternally(indices):
    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)
    return itertools.chain.from_iterable(infinite_shuffles())


def grouper(iterable, n):
    return zip(*[iter(iterable)] * n)
