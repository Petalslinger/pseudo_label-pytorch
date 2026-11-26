#!coding:utf-8
"""接线自检：不训练、不出 checkpoint，只跑几个 batch 确认整条链路是通的。

检查项：
    1. 三个模型都能构造，参数量与预期一致
    2. 前向输出 (N, 10)，logits 有限，反向能流到第一个卷积层
    3. 真实数据 + 真实 DataLoader + 真实 Trainer 跑 N 个 batch，
       AMP 开着不溢出，labeled / unlabeled 损失都非零
    4. alpha 权重斜坡在 T1 / 中段 / T2 之后取值正确
    5. 测试集分层抽样前向能跑通，正确率落在 0~1

用法（在 lenet 目录下）：
    python verify.py [--datadir DIR] [--batches 4]

全部通过时退出码 0。
"""
import argparse
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import torch

from core import common
from core.data import NO_LABEL
from core.trainer import PseudoLabelTrainer
from models.lenet import MODELS, build, count_parameters

HERE = os.path.dirname(os.path.abspath(__file__))

_ok = True


def check(name, cond, detail=''):
    global _ok
    if not cond:
        _ok = False
    print('  [{}] {}{}'.format('OK  ' if cond else 'FAIL', name,
                               ('  -> ' + detail) if detail else ''))
    return cond


class _ListWrap(object):
    """把 itertools.islice 包成有 __len__ 的序列，Trainer 要用 len() 算均值。"""

    def __init__(self, it, n):
        self.it, self.n = it, n

    def __len__(self):
        return self.n

    def __iter__(self):
        return self.it


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--datadir', default=None, help='CIFAR-10 的 by-image 目录，默认自动找')
    p.add_argument('--npz-dir', default=None, help='已缓存的 npz 目录，默认自动找')
    p.add_argument('--labels', default=None, help='标签文件，默认 4000_balanced_labels/10.txt')
    p.add_argument('--batches', type=int, default=4)
    p.add_argument('--workers', type=int, default=0)
    a = p.parse_args(argv)

    a.datadir, a.npz_dir = common.resolve_data(a.datadir, a.npz_dir)
    a.labels = common.resolve_labels(a.labels)
    print('data dir:', a.datadir or '(无)', ' npz dir:', a.npz_dir or '(无)')
    print('labels  :', a.labels)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device)

    # ---------- 1. 模型与参数量 ----------
    print('\n[1] 模型构造与参数量')
    n5 = count_parameters(build('lenet5', 10))
    n_small = count_parameters(build('lenet_cifar_small', 10))
    n_big = count_parameters(build('lenet_cifar', 10))
    print('    lenet5            : {:,}'.format(n5))
    print('    lenet_cifar_small : {:,}'.format(n_small))
    print('    lenet_cifar       : {:,}'.format(n_big))
    check('lenet5 是原版 62,006 参数', n5 == 62006, '{:,}'.format(n5))
    check('lenet_cifar 约 1.14M', 1_100_000 < n_big < 1_200_000, '{:,}'.format(n_big))
    check('lenet_cifar_small 约 0.29M', 280_000 < n_small < 290_000, '{:,}'.format(n_small))

    # ---------- 2. 前向 + 反向 ----------
    print('\n[2] 前向与反向')
    for name in ('lenet5', 'lenet_cifar_small', 'lenet_cifar'):
        net = build(name, 10).to(device)
        x = torch.randn(8, 3, 32, 32, device=device)
        y = net(x)
        check('{} 输出 (8, 10)'.format(name), tuple(y.shape) == (8, 10), str(tuple(y.shape)))
        check('{} logits 有限'.format(name), bool(torch.isfinite(y).all()))
        y.sum().backward()
        first = net.features[0] if hasattr(net, 'features') else net.conv1
        g = first.weight.grad
        check('{} conv1 拿到梯度'.format(name),
              g is not None and bool(torch.isfinite(g).all()))

    # ---------- 3. 真实数据 + Trainer ----------
    print('\n[3] 真实数据 + Trainer 跑 {} 个 batch'.format(a.batches))
    bs, labeled_bs = 128, 64
    train_loader, eval_loader, trainset = common.build_loaders(
        a.datadir, a.labels, bs, labeled_bs, workers=a.workers,
        cache_dir=os.path.join(HERE, 'cache'), npz_dir=a.npz_dir)
    check('训练集 50000 张', len(trainset) == 50000, str(len(trainset)))
    check('测试集 10000 张', len(eval_loader.dataset) == 10000, str(len(eval_loader.dataset)))

    net = MODELS['lenet_cifar'](len(trainset.classes)).to(device)
    crit = common.build_loss_fn()
    opt = common.build_optimizer(net.parameters(), 1e-3)
    tr = PseudoLabelTrainer(net, opt, crit, device, labeled_bs, t1=30, t2=100, af=0.3,
                            amp=True, save_dir=None)

    # 直接把 epoch 设到斜坡中段，这样无标签损失真的会参与，能验证伪标签通路
    tr.epoch = 65
    res = tr._iteration(_ListWrap(itertools.islice(train_loader, a.batches), a.batches),
                        print_freq=0, is_train=True)
    print('    train loss {:.4f}  labeled {:.4f}  unlabeled {:.4f}  acc {:.2%}'.format(
        res['loss'], res['labeled_loss'], res['unlabeled_loss'], res['acc']))
    check('train loss 有限且为正', res['loss'] > 0 and res['loss'] == res['loss'],
          '{:.4f}'.format(res['loss']))
    check('labeled loss 非零', res['labeled_loss'] > 0, '{:.4f}'.format(res['labeled_loss']))
    check('unlabeled loss 非零（伪标签真的在参与）', res['unlabeled_loss'] > 0,
          '{:.4f}'.format(res['unlabeled_loss']))
    check('train acc 在 0~1', 0.0 <= res['acc'] <= 1.0, '{:.2%}'.format(res['acc']))

    # 抽一个 batch 确认标签布局：一半有标签一半 NO_LABEL
    xb, yb = next(iter(train_loader))
    n_unlab = int(yb.eq(NO_LABEL).sum())
    check('每个 batch 含无标签样本', n_unlab == bs - labeled_bs,
          '{} 个 NO_LABEL / {}'.format(n_unlab, bs))

    # ---------- 4. 权重斜坡 ----------
    print('\n[4] alpha 权重斜坡')
    a0, a65, a150 = tr.unlabeled_weight(0), tr.unlabeled_weight(65), tr.unlabeled_weight(150)
    print('    alpha: ep0={:.3f} ep65={:.3f} ep150={:.3f}'.format(a0, a65, a150))
    check('T1 之前为 0', abs(a0) < 1e-9)
    check('T1~T2 之间线性爬升', 0.1 < a65 < 0.2, '{:.3f}'.format(a65))
    check('T2 之后封顶 af', abs(a150 - 0.3) < 1e-9, '{:.3f}'.format(a150))

    # ---------- 5. 测试集分层抽样 ----------
    # 测试集按文件名排序，前 1000 张全是飞机；直接取前几个 batch 得到的正确率没有
    # 意义（全猜飞机就 100%）。这里 10 类各取 32 张，共 320 张。
    print('\n[5] 测试集前向（分层抽样 320 张）')
    from torch.utils.data import DataLoader, Subset
    test_ds = eval_loader.dataset
    per_cls = {}
    for i, (_, lab) in enumerate(test_ds.imgs):
        per_cls.setdefault(int(lab), []).append(i)
    pick = [i for lab in sorted(per_cls) for i in per_cls[lab][:32]]
    sub_loader = DataLoader(Subset(test_ds, pick), batch_size=64, shuffle=False, num_workers=0)

    tr.epoch = 0
    r = tr._iteration(_ListWrap(iter(sub_loader), len(sub_loader)), print_freq=0, is_train=False)
    print('    test acc {:.2%}  loss {:.4f}  (10 类各 32 张，随机猜测 10%)'.format(
        r['acc'], r['loss']))
    check('test acc 在 0~1', 0.0 <= r['acc'] <= 1.0, '{:.2%}'.format(r['acc']))
    check('分层子集覆盖 10 类', len(per_cls) == 10, '{} 类'.format(len(per_cls)))

    print('\n' + ('全部通过' if _ok else '有失败项，见上面 [FAIL]'))
    return 0 if _ok else 1


if __name__ == '__main__':
    sys.exit(main())
