#!coding:utf-8
"""LeNet 家族：原版 LeNet-5 与面向 32x32 彩色图的 LeNet-CIFAR。

两个模型的拓扑都来自 LeCun et al., 1998（两个 5x5 卷积 + 两次 2x2 池化 +
三层全连接），区别只在宽度、padding 和归一化：

    LeNet5        28x28 单通道手写数字，6/16 通道，62,006 参数
    LeNetCIFAR    32x32 三通道彩色，C1/C2 通道加宽，卷积后接 BatchNorm，
                  fc1 后加 Dropout，默认 1,136,810 参数

为什么给 CIFAR-10 单独做一个变体（写报告时可以直接引用这三条）：

1. 容量不足。4000 张带标签样本要撑起 10 类彩色图像，62k 参数的 LeNet-5
   在纯监督预热阶段就欠拟合，训练集正确率上不去；epoch > T1 后伪标签本身
   就是错的，alpha 一升反而把测试正确率拖下来。
2. 没有 BatchNorm。Adam + AMP 下前几个 epoch 激活尺度漂移明显，fp16 更容易
   溢出，只能靠调小学习率兜底，收敛变慢。
3. 没有 Dropout。4000 标签对 1.1M 参数仍然偏少，fc1 后加 0.3 的 Dropout
   抑制过拟合，验证集曲线更平。

结构（默认 c1=32, c2=64, f1=256, f2=128, in_hw=32）：

    conv1  3  -> c1  k=5 p=2  BN ReLU  pool2    32 -> 16
    conv2  c1 -> c2  k=5 p=2  BN ReLU  pool2    16 -> 8
    fc1    c2*8*8 -> f1      ReLU Dropout
    fc2    f1 -> f2          ReLU
    fc3    f2 -> num_classes

单独自检（在 lenet 目录下）：

    python -m models.lenet
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- 原版 LeNet-5
class LeNet5(nn.Module):
    """LeCun 1998 的 LeNet-5 骨架，输入 1x28x28（MNIST）。

    原论文用的是 tanh 和平均池化，这里沿用仓库旧实现的 ReLU + 最大池化，
    只保留拓扑；对 CIFAR-10 需要先转成 3 通道 32x32（见 forward 里的兼容处理）。
    """

    def __init__(self, num_classes=10, in_channels=3):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, 6, kernel_size=5)   # stride=1, padding=0
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        out = F.relu(self.conv1(x))          # 32 -> 28
        out = F.max_pool2d(out, 2)           # 28 -> 14
        out = F.relu(self.conv2(out))        # 14 -> 10
        out = F.max_pool2d(out, 2)           # 10 -> 5
        out = out.view(out.size(0), -1)
        out = F.relu(self.fc1(out))
        out = F.relu(self.fc2(out))
        return self.fc3(out)


# ------------------------------------------------------- 面向 CIFAR-10 的变体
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
                 p_drop=0.3, in_hw=32, in_channels=3):
        super(LeNetCIFAR, self).__init__()
        if in_hw % 4 != 0:
            raise ValueError('in_hw 必须能被 4 整除（两次 2x2 池化）')

        # 两个 5x5 卷积 + 两次 2x2 最大池化，这是 LeNet 的骨架。
        # padding=2 是相对原版唯一的几何改动：保持特征图边长，让池化只降采样，
        # 否则 32x32 过两次 5x5 卷积会掉到 20x20，感受野和容量都对不上 CIFAR。
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=5, padding=2, bias=False),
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


# ---------------------------------------------------------------- 注册表
def _small(num_classes):
    """窄一半的版本，约 0.29M 参数，给"参数量 vs 正确率"的消融用。"""
    return LeNetCIFAR(num_classes, c1=16, c2=32, f1=128, f2=64)


def _lenet5(num_classes):
    return LeNet5(num_classes)


# 名字 -> 工厂函数，train.py / evaluate.py 都用这张表
MODELS = {
    'lenet5': _lenet5,
    'lenet_cifar_small': _small,
    'lenet_cifar': LeNetCIFAR,
}

DEFAULT_MODEL = 'lenet_cifar'


def build(name, num_classes=10, **kw):
    if name not in MODELS:
        raise KeyError('未知模型 {!r}，可选：{}'.format(name, ', '.join(sorted(MODELS))))
    return MODELS[name](num_classes, **kw)


def describe():
    """打印各模型的参数量，写报告时直接抄。"""
    print('{:<20} {:>12} {:>8}'.format('model', 'params', 'MB(fp32)'))
    print('-' * 44)
    for name in ('lenet5', 'lenet_cifar_small', 'lenet_cifar'):
        m = build(name, 10)
        n = count_parameters(m)
        print('{:<20} {:>12,} {:>8.2f}'.format(name, n, n * 4 / 2 ** 20))


if __name__ == '__main__':
    describe()
    print()
    for name in ('lenet5', 'lenet_cifar_small', 'lenet_cifar'):
        net = build(name, 10)
        x = torch.randn(2, 3, 32, 32)
        y = net(x)
        y.sum().backward()
        g = net.features[0].weight.grad if hasattr(net, 'features') else net.conv1.weight.grad
        print('{:<20} out={} conv1.grad={}'.format(name, tuple(y.shape), tuple(g.shape)))
