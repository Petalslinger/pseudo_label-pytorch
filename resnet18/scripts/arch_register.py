#!coding:utf-8
"""把新写的 LeNet 变体注册进仓库的 arch 表，**不改动任何现有文件**。

原理：`architectures/arch.py` 里的 `arch` 是一个模块级 dict，
`main.py` 和 `resnet18/scripts/evaluate.py` 都是 `from architectures.arch import arch`
拿到同一个 dict 对象的引用。所以在这里往这个 dict 里加键，
所有已经 import 过它的模块都能看到，不需要改它们的源码。

用法（必须在调用 main() / evaluate.main() **之前** import）：

    import arch_register  # noqa: F401

注册的名字：

    lenet_cifar        LeNet + BN + 加宽通道，1.14M 参数（推荐）
    lenet_cifar_small  同上但窄一半，约 0.30M 参数（更接近 LeNet-5 容量）
    lenet              仓库原有的 LeNet-5 原版，62k 参数（本来就有）

自检：
    python resnet18/scripts/arch_register.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # resnet18/：architectures/ util/

from architectures.arch import arch
from architectures.lenet_cifar import LeNetCIFAR, count_parameters

# 推荐配置：1.14M 参数，ResNet18 的 1/10，原版 LeNet-5 的 18 倍
arch['lenet_cifar'] = LeNetCIFAR

# 小一号：给"参数量 vs 正确率"的消融用
arch['lenet_cifar_small'] = lambda num_classes: LeNetCIFAR(
    num_classes, c1=16, c2=32, f1=128, f2=64)


def describe():
    """打印各注册项的参数总量，方便写报告。"""
    from architectures.lenet import LeNet
    from architectures.resnet import ResNet18
    rows = [
        ('lenet', LeNet(10)),
        ('lenet_cifar_small', arch['lenet_cifar_small'](10)),
        ('lenet_cifar', LeNetCIFAR(10)),
        ('resnet18', ResNet18(10)),
    ]
    print('{:<20} {:>12}'.format('arch', 'params'))
    print('-' * 34)
    for name, m in rows:
        print('{:<20} {:>12,}'.format(name, count_parameters(m)))


if __name__ == '__main__':
    describe()
