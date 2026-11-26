#!coding:utf-8
"""LeNet 系列骨干网络，为 CIFAR-10 半监督实验改写。

仓库原有的 architectures/lenet.py 是 LeNet-5 原版（62,006 参数），197 年为
32x32 单通道手写数字设计。直接拿它跑 CIFAR-10（32x32 三通道彩色、10 类）
有两个实际问题：

1. **容量不足。** 4000 张带标签样本要撑起 10 类彩色图像分类。62k 参数的
   模型在 alpha=0 的纯监督预热阶段就欠拟合，训练集正确率上不去，于是
   epoch>30 时伪标签本身就是错的，alpha 一升反而拖低测试正确率。
2. **没有 BatchNorm。** Adam + AMP 下前几个 epoch 的激活尺度漂移明显，
   fp16 更容易溢出，只能靠调小学习率兜底，收敛变慢。

本文件在**保持 LeNet 拓扑不变**（两个 5x5 卷积 + 两次 2x2 最大池化 +
三层全连接，就是 LeCun 1998 那套骨架）的前提下做了三处工程改造，
每处都写清理由，便于写进实验报告：

    conv1  3 -> C1   k=5 p=2   BN ReLU  pool2     32 -> 16
    conv2  C1 -> C2  k=5 p=2   BN ReLU  pool2     16 -> 8
    fc1    C2*8*8 -> F1        ReLU Dropout
    fc2    F1 -> F2            ReLU
    fc3    F2 -> num_classes

    (a) 通道加宽 6/16 -> 32/64：给彩色三通道和 10 类留出表达空间
    (b) 卷积后接 BatchNorm：稳住激活尺度，AMP 下不溢出，收敛更快
    (c) fc1 后加 Dropout(0.3)：4000 标签对 1.1M 参数仍然偏少，抑制过拟合

默认 c1=32 c2=64 f1=256 f2=128，共约 1.14M 参数，
是原版 LeNet-5 的 18.3 倍、ResNet18（11.17M）的 1/10。

单独自检：
    python -m architectures.lenet_cifar
"""
import torch
import torch.nn as nn


class LeNetCIFAR(nn.Module):
    """LeNet 拓扑 + BatchNorm + 加宽通道，面向 32x32 彩色图像。

    参数
    ----
    num_classes : 类别数，CIFAR-10 是 10
    c1, c2      : 两个卷积层的输出通道数
    f1, f2      : 两个隐藏全连接层的宽度
    p_drop      : fc1 后的 Dropout 概率
    in_hw       : 输入边长，默认 32；两次 2x2 池化后变成 in_hw/4
    """

    def __init__(self, num_classes=10, c1=32, c2=64, f1=256, f2=128,
                 p_drop=0.3, in_hw=32):
        super(LeNetCIFAR, self).__init__()
        if in_hw % 4 != 0:
            raise ValueError('in_hw 必须能被 4 整除（两次 2x2 池化）')

        # 两个 5x5 卷积 + 两次 2x2 最大池化，这是 LeNet 的骨架
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(c1, c2, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        flat = c2 * (in_hw // 4) * (in_hw // 4)
        # 三层全连接，对应 LeNet 的 fc1/fc2/fc3
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, f1),
            nn.ReLU(inplace=True),
            nn.Dropout(p=p_drop),
            nn.Linear(f1, f2),
            nn.ReLU(inplace=True),
            nn.Linear(f2, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def count_parameters(model):
    """可训练参数总数。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build(num_classes=10, **kw):
    """给 architectures.arch 用的工厂函数。"""
    return LeNetCIFAR(num_classes, **kw)


if __name__ == '__main__':
    net = LeNetCIFAR(10)
    x = torch.randn(2, 3, 32, 32, requires_grad=False)
    y = net(x)
    print('output shape :', tuple(y.shape))
    print('parameters   : {:,}'.format(count_parameters(net)))

    # 反向跑一遍，确认梯度能流到最底层卷积
    y.sum().backward()
    g = net.features[0].weight.grad
    print('conv1 grad   :', None if g is None else tuple(g.shape))

    # 和原版 LeNet-5 对比一下容量
    try:
        from architectures.lenet import LeNet
        n5 = count_parameters(LeNet(10))
        n = count_parameters(net)
        print('LeNet-5 原版 : {:,}'.format(n5))
        print('放大倍数     : {:.1f}x'.format(n / n5))
    except Exception as e:                      # 单独运行时可能不在仓库根目录
        print('[warn] 无法导入原版 LeNet 做对比:', e)
