# -*- coding: utf-8 -*-
"""把本地已下载的 cifar-10-batches-py 解包成 by-image 目录结构。

与 data-local/unpack/unpack_cifar10.py 的文件命名完全一致：
  test/      : 0_airplane.png ... 9999_truck.png      (按 test_batch 顺序)
  train+val/ : 0_airplane.png ... 49999_truck.png     (按 data_batch_1..5 顺序)
"""
import os
import pickle
import sys

import numpy as np
from PIL import Image

# 本文件在 data-local/unpack/ 下，两级 dirname 即 data-local/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'raw', 'cifar-10-python', 'cifar-10-batches-py')
# 默认与 data-local/unpack/prepare_cifar10.sh 的输出位置一致；也可用第一个命令行参数指定
OUT = (sys.argv[1] if len(sys.argv) > 1
       else os.path.join(ROOT, 'images', 'cifar', 'cifar10', 'by-image'))


def load(name):
    with open(os.path.join(SRC, name), 'rb') as f:
        return pickle.load(f, encoding='latin1')


def unpack(fname, target_dir, start_idx, names):
    data = load(fname)
    labels = data['labels']  # int 类别下标
    arr = data['data']
    for i in range(len(labels)):
        name = names[labels[i]]
        subdir = os.path.join(target_dir, name)
        os.makedirs(subdir, exist_ok=True)
        img = arr[i].reshape(3, 32, 32).transpose(1, 2, 0)
        Image.fromarray(img).save(os.path.join(subdir, '{}_{}.png'.format(start_idx + i, name)))
    return len(labels)


def main():
    meta = load('batches.meta')
    names = meta['label_names']
    print('label names:', names)
    test_dir = os.path.join(OUT, 'test')
    train_dir = os.path.join(OUT, 'train+val')

    n = unpack('test_batch', test_dir, 0, names)
    print('test images:', n)

    start = 0
    for b in range(1, 6):
        c = unpack('data_batch_{}'.format(b), train_dir, start, names)
        start += c
        print('batch', b, '->', start)
    print('train+val images:', start)

    for d, expect in ((test_dir, 10000), (train_dir, 50000)):
        total = sum(len(fs) for _, _, fs in os.walk(d))
        print(d, 'files on disk:', total, 'expect', expect)
        assert total == expect


if __name__ == '__main__':
    main()
