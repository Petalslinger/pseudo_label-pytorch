#!coding:utf-8
"""验证训练日志真的把每个 epoch 的进度写进了文件（不跑完整训练）。

只取前 8 个 batch 跑一次 train/test，检查日志文件里出现
  >>>[train]loss ... 和 >>>[test]loss ...
证明 Trainer 的 print 输出经 scripts.logutil 的 Tee 落盘。
"""
import itertools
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

from logutil import setup_log, log_header, close_log
from util.Config import parse_dict_args
from util import datasets, Trainer
from architectures.arch import arch
from util.datasets import NO_LABEL
import main as runner


def main():
    tag = 'logverify'
    path = setup_log(tag=tag, prefix='train')
    log_header({'purpose': '日志落盘验证（仅 8 个 batch）'})

    args = parse_dict_args(
        is_parallel=False, workers=0, gpu=0, checkpoint_epochs=0,
        dataset='cifar10', batch_size=128, labeled_batch_size=64,
        print_freq=2, train_subdir='train+val', eval_subdir='test',
        arch='resnet18', loss='soft', optim='adam', epochs=1, lr=1e-3,
        momentum=0.9, weight_decay=5e-4, nesterov=True, lr_scheduler='cos',
        steps='100', gamma=0.5, min_lr=1e-4, t1=0, t2=1, af=0.3,
        labels='data-local/labels/cifar10/4000_balanced_labels/10.txt',
    )
    args.amp = True

    ds_cfg = datasets.cifar10(datadir='data-local/images/cifar/cifar10/by-image')
    ds_cfg.pop('num_classes')
    train_loader, eval_loader = runner.create_data_loaders(**ds_cfg, config=args)

    # 只取前 8 个 batch，避免占用 GPU 太久（用户的主训练还在跑）
    train_loader = list(itertools.islice(train_loader, 8))
    eval_loader = list(itertools.islice(eval_loader, 8))

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = arch['resnet18'](10).to(device)
    crit = runner.create_loss_fn(args)
    opt = runner.create_optim(net.parameters(), args)
    tr = Trainer.PseudoLabel(net, opt, crit, device, args, writer=None)

    tr.epoch = 1                      # 让 alpha 处于爬升段
    tr.train(train_loader, print_freq=2)
    tr.test(eval_loader, print_freq=2)

    print('\n[verify] 日志文件:', path)
    close_log()

    txt = open(path, encoding='utf-8').read()
    checks = [
        ('含 [train]loss 行', '[train]loss' in txt),
        ('含 [test]loss 行', '[test]loss' in txt),
        ('含 labeled/unlabeled 分解', 'labeled loss' in txt and 'unlabeled loss' in txt),
        ('含 epoch 汇总行', '>>>[train]loss' in txt),
        ('含运行环境抬头', 'torch' in txt and 'GPU' in txt),
        ('含中文未乱码', '日志落盘验证' in txt),
    ]
    print('\n=== 日志内容校验 ===')
    ok = True
    for name, passed in checks:
        print('{} {}'.format('[ OK ]' if passed else '[FAIL]', name))
        ok = ok and passed
    print('\n日志总行数:', len(txt.splitlines()))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
