#!coding:utf-8
"""LeNet 变体的接入自检：不训练、不出 checkpoint，只跑几个 batch 验证接线正确。

检查项：
    1. arch 表里能查到 lenet_cifar / lenet_cifar_small
    2. 参数量与预期一致
    3. 前向输出形状 (N, 10)，logits 有限
    4. 反向能流到第一个卷积层
    5. 真实数据 + 真实 DataLoader + 真实 Trainer 跑 4 个 batch，
       AMP 开着不溢出，labeled/unlabeled 损失都非零
    6. 测试前向能跑通并给出 0~1 之间的正确率

用法：
    python resnet18/scripts/verify_lenet.py [--datadir DIR]

全部通过时退出码 0。
"""
import argparse
import os
import sys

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

import torch

import arch_register  # noqa: F401  注册新架构
from architectures.arch import arch
from architectures.lenet_cifar import LeNetCIFAR, count_parameters

DEFAULT_DATA = 'data-local/images/cifar/cifar10/by-image'

ok_all = True


def check(name, cond, detail=''):
    global ok_all
    mark = 'OK  ' if cond else 'FAIL'
    if not cond:
        ok_all = False
    print('  [{}] {}{}'.format(mark, name, ('  -> ' + detail) if detail else ''))
    return cond


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datadir', default=DEFAULT_DATA)
    ap.add_argument('--batches', type=int, default=4)
    ap.add_argument('--workers', type=int, default=0)
    a = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device)

    # ---------- 1. 注册 ----------
    print('\n[1] arch 表注册')
    check("'lenet_cifar' in arch", 'lenet_cifar' in arch)
    check("'lenet_cifar_small' in arch", 'lenet_cifar_small' in arch)
    check('原有 arch 未被破坏', 'resnet18' in arch and 'lenet' in arch)

    # ---------- 2. 参数量 ----------
    print('\n[2] 参数量')
    n_big = count_parameters(LeNetCIFAR(10))
    n_small = count_parameters(arch['lenet_cifar_small'](10))
    print('    lenet_cifar      : {:,}'.format(n_big))
    print('    lenet_cifar_small: {:,}'.format(n_small))
    check('lenet_cifar 约 1.14M', 1_100_000 < n_big < 1_200_000, '{:,}'.format(n_big))
    check('lenet_cifar_small 约 0.29M', 280_000 < n_small < 290_000, '{:,}'.format(n_small))

    # ---------- 3/4. 前向 + 反向 ----------
    print('\n[3] 前向与反向')
    net = LeNetCIFAR(10).to(device)
    x = torch.randn(8, 3, 32, 32, device=device)
    y = net(x)
    check('输出形状 (8, 10)', tuple(y.shape) == (8, 10), str(tuple(y.shape)))
    check('logits 全部有限', bool(torch.isfinite(y).all()))
    y.sum().backward()
    g = net.features[0].weight.grad
    check('conv1 拿到梯度', g is not None and bool(torch.isfinite(g).all()),
          None if g is None else str(tuple(g.shape)))

    # ---------- 5. 真实数据 + 真实 Trainer ----------
    print('\n[5] 真实数据 + Trainer 跑 {} 个 batch'.format(a.batches))
    from util.Config import parse_dict_args
    import main as runner
    from util import Trainer

    os.environ['PSEUDO_DATA_DIR'] = a.datadir
    import util.datasets as ds_mod
    ds_mod.DEFAULT_DATADIR = a.datadir

    cfg = parse_dict_args(
        is_parallel=False, workers=a.workers, gpu=0, checkpoint_epochs=0,
        dataset='cifar10', batch_size=128, labeled_batch_size=64, print_freq=0,
        train_subdir='train+val', eval_subdir='test', arch='lenet_cifar',
        loss='soft', optim='adam', epochs=1, lr=1e-3, momentum=0.9,
        weight_decay=5e-4, nesterov=True, lr_scheduler='cos', steps='100',
        gamma=0.5, min_lr=1e-4, t1=30, t2=100, af=0.3,
        labels='data-local/labels/cifar10/4000_balanced_labels/10.txt',
    )
    cfg.amp = True
    cfg.channels_last = False
    cfg.threads = 2
    cfg.prefetch = 2
    cfg.tf32 = False
    cfg.resume = ''
    cfg.eval_freq = 1
    cfg.save_dir = None
    cfg.save_freq = 0

    dataset_config = ds_mod.cifar10()
    num_classes = dataset_config.pop('num_classes')
    train_loader, eval_loader = runner.create_data_loaders(
        **dataset_config, config=cfg)
    print('    labeled/unlabeled 批次已就绪')

    net = arch['lenet_cifar'](num_classes).to(device)
    crit = runner.create_loss_fn(cfg)
    opt = runner.create_optim(net.parameters(), cfg)
    tr = Trainer.PseudoLabel(net, opt, crit, device, cfg, writer=None,
                             save_dir=None, save_freq=0)

    import itertools
    sub = itertools.islice(train_loader, a.batches)
    res = tr._iteration(_ListWrap(sub, a.batches), print_freq=0, is_train=True)
    print('    train loss {:.4f}  labeled {:.4f}  unlabeled {:.4f}  acc {:.2%}'.format(
        res['loss'], res['labeled_loss'], res['unlabeled_loss'], res['acc']))
    check('train loss 有限且为正', res['loss'] > 0 and res['loss'] == res['loss'],
          '{:.4f}'.format(res['loss']))
    check('labeled loss 非零', res['labeled_loss'] > 0, '{:.4f}'.format(res['labeled_loss']))
    check('unlabeled loss 非零（伪标签真的在参与）', res['unlabeled_loss'] > 0,
          '{:.4f}'.format(res['unlabeled_loss']))
    check('train acc 在 0~1', 0.0 <= res['acc'] <= 1.0, '{:.2%}'.format(res['acc']))

    # alpha 斜坡也要确认没被改动
    tr.epoch = 0
    a0 = tr.unlabeled_weight()
    tr.epoch = 65
    a65 = tr.unlabeled_weight()
    tr.epoch = 150
    a150 = tr.unlabeled_weight()
    print('    alpha: ep0={:.3f} ep65={:.3f} ep150={:.3f}'.format(a0, a65, a150))
    check('alpha 在 T1 前为 0', abs(a0) < 1e-9)
    check('alpha 在 T1~T2 之间线性爬升', 0.1 < a65 < 0.2, '{:.3f}'.format(a65))
    check('alpha 到 T2 后封顶 af', abs(a150 - 0.3) < 1e-9, '{:.3f}'.format(a150))

    # ---------- 6. 测试前向 ----------
    # 注意：测试集按文件名排序，前 1000 张全是飞机。直接取前几个 batch 会得到
    # 一个「全是同一类」的子集，正确率没有意义（全猜飞机就能 100%）。
    # 这里换成打乱后的分层子集，10 类各取 32 张，共 320 张。
    print('\n[6] 测试集前向（分层抽样 320 张）')
    from torch.utils.data import Subset
    test_ds = eval_loader.dataset
    per_cls = {}
    for i, (_, lab) in enumerate(test_ds.imgs):
        per_cls.setdefault(int(lab), []).append(i)
    pick = []
    for lab, idxs in sorted(per_cls.items()):
        pick.extend(idxs[:32])
    sub_loader = torch.utils.data.DataLoader(
        Subset(test_ds, pick), batch_size=64, shuffle=False, num_workers=0)

    tr.model.eval()
    with torch.no_grad():
        r = tr._iteration(_ListWrap(iter(sub_loader), len(sub_loader)),
                          print_freq=0, is_train=False)
    print('    test acc {:.2%}  loss {:.4f}  (10 类各 32 张，随机猜测=10%)'.format(
        r['acc'], r['loss']))
    check('test acc 在 0~1', 0.0 <= r['acc'] <= 1.0, '{:.2%}'.format(r['acc']))
    check('分层子集覆盖 10 类', len(per_cls) == 10, '{} 类'.format(len(per_cls)))

    print('\n' + ('全部通过' if ok_all else '有失败项，见上面 [FAIL]'))
    return 0 if ok_all else 1


class _ListWrap(object):
    """把 itertools.islice 包成有 __len__ 的序列，Trainer 要用 len() 算均值。"""

    def __init__(self, it, n=None):
        self.it = it
        self.n = n

    def __len__(self):
        return self.n if self.n is not None else 999

    def __iter__(self):
        return self.it


if __name__ == '__main__':
    sys.exit(main())
