#!coding:utf-8
"""只测 CPU 侧数据管线吞吐（不碰 GPU，避免干扰正在跑的训练）。

回答一个问题：每个 step 需要 128 张图 / 51.5 ms ≈ 2485 张/秒，
4 个 DataLoader worker 到底供得上吗？供不上就是数据瓶颈，供得上就是 GPU 算力瓶颈。
"""
import os
import sys
import time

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

import numpy as np

from util.fastdata import ArrayFolder


def bench_raw(ds, n=3000):
    """单进程直接调 __getitem__，测纯 CPU 增强成本。"""
    ds.train = True
    idx = np.random.randint(0, len(ds), n)
    t0 = time.perf_counter()
    for i in idx:
        ds[int(i)]
    dt = time.perf_counter() - t0
    return n / dt, dt / n * 1000


def bench_loader(root, workers, n_batches=60, bs=128):
    import torch
    ds = ArrayFolder(root, train=True)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=bs, shuffle=True, num_workers=workers,
        pin_memory=False, persistent_workers=workers > 0,
        drop_last=True)
    it = iter(loader)
    # 预热 5 个 batch（worker 启动 + 缓存）
    for _ in range(5):
        next(it)
    t0 = time.perf_counter()
    for _ in range(n_batches):
        next(it)
    dt = time.perf_counter() - t0
    if workers > 0:
        del it
    return n_batches * bs / dt


def main():
    root = 'data-local/images/cifar/cifar10/by-image/train+val'
    if not os.path.isdir(root):
        root = 'data-local/images/cifar/cifar10/by-image/train+val'
    print('数据目录:', root)

    import torch
    print('CPU 逻辑核数:', os.cpu_count(),
          ' torch 线程:', torch.get_num_threads())

    ds = ArrayFolder(root, train=True)
    print('数据集:', len(ds), '张, 内存数组', ds.x.shape, ds.x.dtype)

    # 1) 纯 CPU 增强成本
    t0 = time.perf_counter()
    ds2 = ArrayFolder(root, train=True)
    print('  载入（命中 npz 缓存）耗时 {:.2f} s'.format(time.perf_counter() - t0))

    rate1, per_ms = bench_raw(ds)
    print('\n[单进程] __getitem__ 增强: {:.0f} 张/秒  单张 {:.2f} ms'.format(rate1, per_ms))

    # 2) 不同 worker 数的 DataLoader 吞吐
    print('\n[DataLoader] 不同 worker 数下的吞吐:')
    print('  {:>8}  {:>12}  {:>10}'.format('workers', '张/秒', '供 2485/s?'))
    for w in (0, 2, 4, 6, 8):
        try:
            r = bench_loader(root, w)
            ok = 'OK' if r >= 2485 else '不够'
            print('  {:>8}  {:>12.0f}  {:>10}'.format(w, r, ok))
        except Exception as e:
            print('  {:>8}  失败: {}'.format(w, e))

    print('\n[结论口径]')
    print('  训练实测 51.5 ms/step，每 step 128 张 → 需要 2485 张/秒')
    print('  若某 worker 数吞吐 < 2485，则该配置下数据管线拖后腿')


if __name__ == '__main__':
    main()
