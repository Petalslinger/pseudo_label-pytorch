#!coding:utf-8
"""在 CIFAR-10 测试集上评估一个 LeNet checkpoint。

    python evaluate.py output/ckpt/lenet_pseudo_ep80/model_best.pth --tag lenet_pseudo_ep80

产出（写到 output/eval/ 下）：
    <tag>_metrics.json  正确率、错误率、混淆矩阵、每类 P/R/F1、置信度分桶
    <tag>_preds.npz     全部 10000 张的 logits / 概率 / 预测 / 真实标签（画图用）
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import numpy as np
import torch
from torch.utils.data import DataLoader

from core.common import CLASSES_CN
from core import common
from core.data import ArrayFolder
from core.logutil import setup_log, log_header, close_log
from models.lenet import MODELS, DEFAULT_MODEL

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def predict(model, loader, device, amp=False):
    model.eval()
    logits_all, y_all = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast('cuda', enabled=amp and str(device).startswith('cuda')):
            out = model(x)
        logits_all.append(out.float().cpu())
        y_all.append(y)
    logits = torch.cat(logits_all)
    y = torch.cat(y_all)
    return logits, torch.softmax(logits, dim=1), y


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('ckpt')
    p.add_argument('--model', default=None,
                   help='模型名，默认从 checkpoint 的 tag 猜（缺省 lenet_cifar）')
    p.add_argument('--datadir', default=None, help='CIFAR-10 的 by-image 目录，默认自动找')
    p.add_argument('--npz-dir', default=None, help='已缓存的 npz 目录，默认自动找')
    p.add_argument('--out', default=os.path.join(HERE, 'output', 'eval'))
    p.add_argument('--tag', default=None, help='输出文件名前缀，默认取 checkpoint 目录名')
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--amp', type=int, default=1)
    p.add_argument('--no-log', action='store_true')
    a = p.parse_args(argv)

    ckpt_dir = os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))
    tag = a.tag or ckpt_dir or os.path.splitext(os.path.basename(a.ckpt))[0]
    model_name = a.model or _guess_model(tag)
    a.datadir, a.npz_dir = common.resolve_data(a.datadir, a.npz_dir)

    log_file = None
    if not a.no_log:
        log_file = setup_log(tag=tag, prefix='eval', logdir=os.path.join(HERE, 'output', 'logs'))
        log_header({'ckpt': a.ckpt, 'model': model_name, 'datadir': a.datadir, 'out': a.out})

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    workers = a.workers
    if workers > 0 and not common._mp_available():
        print('[warn] 当前环境不能开多进程（建管道被拒），退回 workers=0')
        workers = 0
    ds = ArrayFolder(os.path.join(a.datadir, 'test'), train=False,
                     cache_dir=os.path.join(HERE, 'cache'), npz_dir=a.npz_dir)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False,
                        num_workers=workers, pin_memory=True)
    classes = ds.classes

    net = MODELS[model_name](len(classes)).to(device)
    ckpt = torch.load(a.ckpt, map_location=device, weights_only=False)
    state = {k.replace('module.', ''): v for k, v in ckpt.get('weight', ckpt).items()}
    net.load_state_dict(state)
    print('loaded {}  model={}  (epoch {})'.format(a.ckpt, model_name, ckpt.get('epoch', '?')))

    logits, prob, y = predict(net, loader, device, amp=bool(a.amp))
    pred = logits.argmax(1)
    acc = (pred == y).float().mean().item()

    cm = torch.zeros(len(classes), len(classes), dtype=torch.int64)
    for t, pr in zip(y.view(-1), pred.view(-1)):
        cm[t.long(), pr.long()] += 1

    per_class = []
    for i, c in enumerate(classes):
        tp = int(cm[i, i])
        fn = int(cm[i].sum()) - tp
        fp = int(cm[:, i].sum()) - tp
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        per_class.append({
            'class': c, 'cn': CLASSES_CN[i] if i < len(CLASSES_CN) else c,
            'precision': prec, 'recall': rec,
            'f1': 2 * prec * rec / max(prec + rec, 1e-9),
            'support': int(cm[i].sum()),
        })

    # 置信度分桶：模型给出的最大概率 vs 该桶内的实际正确率
    conf = prob.max(1).values
    bins = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0]
    calib = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        n = int(m.sum())
        calib.append({'range': '{:.2f}-{:.2f}'.format(lo, hi), 'n': n,
                      'acc': float((pred[m] == y[m]).float().mean()) if n else None})

    res = {
        'ckpt': a.ckpt, 'model': model_name, 'n_test': int(len(y)),
        'accuracy': acc, 'error_rate': 1 - acc,
        'per_class': per_class,
        'confusion_matrix': cm.tolist(),
        'confidence_bins': calib,
        'mean_confidence': float(conf.mean()),
    }
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, tag + '_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    np.savez(os.path.join(a.out, tag + '_preds.npz'),
             logits=logits.numpy(), prob=prob.numpy(), y=y.numpy(), pred=pred.numpy(),
             x=ds.x[:2000], classes=np.array(classes, dtype=object))

    print('=== {} ==='.format(a.ckpt))
    print('test accuracy: {:.4f}  error rate: {:.4f}  ({} images)'.format(
        acc, 1 - acc, len(y)))
    print('mean confidence: {:.4f}'.format(conf.mean()))
    print('per-class recall:', {c['cn']: round(c['recall'], 4) for c in per_class})
    print('saved ->', os.path.join(a.out, tag + '_metrics.json'))
    if log_file:
        print('日志已写入:', log_file)
        close_log()
    return 0


def _guess_model(tag):
    """从 tag 里认模型名，认不出来就用默认的 lenet_cifar。"""
    for name in sorted(MODELS, key=len, reverse=True):
        if name in tag:
            return name
    return DEFAULT_MODEL


if __name__ == '__main__':
    sys.exit(main())
