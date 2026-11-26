#!coding:utf-8
"""把 by-image 目录结构一次性读进内存（uint8 数组），加速 CIFAR-10 训练。

原始仓库用 torchvision.ImageFolder 逐张 PIL 读盘，5 万张 32×32 小图每 epoch 都要
重新解码，实测约 117 s/epoch；改成常驻内存数组后数据加载不再是瓶颈。
增强（随机平移 + 反射填充 + 随机水平翻转）改在张量上做，与
util/datasets.RandomTranslateWithReflect 的几何含义一致。
"""
import os

import numpy as np
import torch
from torch.utils.data import Dataset

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data-local', 'cache')

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)


def _load_folder(root, cache_name, force=False):
    """读 root 下 ImageFolder 结构的全部图片，返回 (uint8 [N,32,32,3], int64 labels, classes, names)。"""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, cache_name + '.npz')
    if os.path.exists(cache) and not force:
        z = np.load(cache, allow_pickle=True)
        return z['x'], z['y'], list(z['classes']), list(z['names'])

    from PIL import Image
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
    np.savez_compressed(cache, x=x, y=y, classes=np.array(classes, dtype=object),
                        names=np.array(names, dtype=object))
    print('cached {} -> {}  shape={}'.format(root, cache, x.shape))
    return x, y, classes, names


class ArrayFolder(Dataset):
    """内存版 ImageFolder：保留 imgs / class_to_idx 接口，供 relabel_dataset 复用。"""

    def __init__(self, root, train=True, force_reload=False):
        name = 'train' if train else 'test'
        self.x, self.y, self.classes, self.names = _load_folder(root, 'cifar10_' + name, force_reload)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.train = train
        # (文件名, 标签)，保持与原 ImageFolder.imgs 的语义一致
        self.imgs = [(self.names[i], int(self.y[i])) for i in range(len(self.y))]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        img = self.x[index]                                  # HWC uint8
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.)
        if self.train:
            t = _random_translate_reflect(t, 4)
            if np.random.rand() < 0.5:
                t = torch.flip(t, dims=[2])
        t = (t - MEAN) / STD
        # 必须读 self.imgs：relabel_dataset 会把无标签样本的标签改写成 NO_LABEL
        return t, int(self.imgs[index][1])


def _random_translate_reflect(t, max_t):
    """等价于 RandomTranslateWithReflect：先反射填充，再随机裁回 32×32。"""
    dx = int(np.random.randint(-max_t, max_t + 1))
    dy = int(np.random.randint(-max_t, max_t + 1))
    pad = max_t
    if pad:
        t = torch.nn.functional.pad(t.unsqueeze(0), (pad, pad, pad, pad), mode='reflect').squeeze(0)
    top = pad - dy
    left = pad - dx
    return t[:, top:top + 32, left:left + 32]
