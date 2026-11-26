#!coding:utf-8
"""在 CIFAR-10 测试集上评估 checkpoint，输出正确率、混淆矩阵、每类指标与预测样例。

用法：
    python resnet18/scripts/evaluate.py resnet18/output/ckpt_pseudo/model_best.pth --out resnet18/output/eval
"""
import argparse
import json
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

import numpy as np
import torch

from util.fastdata import ArrayFolder
from architectures.arch import arch
from logutil import setup_log, log_header, close_log

DEFAULT_DATA = 'data-local/images/cifar/cifar10/by-image'
CLASSES_CN = ['飞机', '汽车', '鸟', '猫', '鹿', '狗', '蛙', '马', '船', '卡车']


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
    prob = torch.softmax(logits, dim=1)
    return logits, prob, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('--arch', default='resnet18')
    ap.add_argument('--datadir', default=DEFAULT_DATA)
    ap.add_argument('--out', default='resnet18/output/eval')
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--tag', default=None, help='输出文件名前缀')
    ap.add_argument('--logdir', default=None, help='日志目录，默认 resnet18/output/logs')
    ap.add_argument('--no-log', action='store_true')
    a = ap.parse_args()

    tag0 = a.tag or os.path.splitext(os.path.basename(a.ckpt))[0]
    log_file = None
    if not a.no_log:
        log_file = setup_log(tag=tag0, prefix='eval', logdir=a.logdir)
        log_header({'ckpt': a.ckpt, 'arch': a.arch, 'datadir': a.datadir,
                    'output': a.out})

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds = ArrayFolder(os.path.join(a.datadir, 'test'), train=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False,
                                         num_workers=a.workers, pin_memory=True)
    classes = ds.classes

    net = arch[a.arch](len(classes)).to(device)
    ckpt = torch.load(a.ckpt, map_location=device, weights_only=False)
    state = ckpt.get('weight', ckpt)
    state = {k.replace('module.', ''): v for k, v in state.items()}
    net.load_state_dict(state)
    print('loaded {} (epoch {})'.format(a.ckpt, ckpt.get('epoch', '?')))

    logits, prob, y = predict(net, loader, device)
    pred = logits.argmax(1)
    acc = (pred == y).float().mean().item()

    # 混淆矩阵
    cm = torch.zeros(len(classes), len(classes), dtype=torch.int64)
    for t, p in zip(y.view(-1), pred.view(-1)):
        cm[t.long(), p.long()] += 1

    # 每类指标
    per_class = []
    for i, c in enumerate(classes):
        tp = int(cm[i, i])
        fn = int(cm[i].sum()) - tp
        fp = int(cm[:, i].sum()) - tp
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        per_class.append({'class': c, 'cn': CLASSES_CN[i], 'precision': prec,
                          'recall': rec, 'f1': f1, 'support': int(cm[i].sum())})

    # 置信度分桶统计：模型给出的最大概率 vs 是否正确
    conf = prob.max(1).values
    bins = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0]
    calib = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        n = int(m.sum())
        calib.append({'range': '{:.2f}-{:.2f}'.format(lo, hi), 'n': n,
                      'acc': float((pred[m] == y[m]).float().mean()) if n else None})

    # 伪标签质量：若把所有测试图当无标签数据，用当前模型的预测做伪标签，准确率即 acc
    res = {
        'ckpt': a.ckpt,
        'arch': a.arch,
        'n_test': int(len(y)),
        'accuracy': acc,
        'error_rate': 1 - acc,
        'per_class': per_class,
        'confusion_matrix': cm.tolist(),
        'confidence_bins': calib,
        'mean_confidence': float(conf.mean()),
    }
    os.makedirs(a.out, exist_ok=True)
    tag = a.tag or os.path.splitext(os.path.basename(a.ckpt))[0]
    with open(os.path.join(a.out, tag + '_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    # 保存预测明细，供报告画图（预测 vs 真实）
    #
    # 注意 x 不能简单取前 2000 张：测试集是 ImageFolder 按文件名排序的，
    # 文件名前缀就是原始索引，所以前 2000 张正好全是 airplane(0-999) 和
    # automobile(1000-1999) 两类。如果只存前 2000 张，画样例时另外 8 个
    # 类别一张都抽不到，报告里的"预测样例"就退化成两列。
    # 这里按"每类均匀抽"存 2000 张，索引一起存下来，画图时按索引回查。
    per_cls = max(1, 2000 // max(1, len(classes)))
    keep = []
    for c in range(len(classes)):
        idx_c = np.where(y.numpy() == c)[0][:per_cls]
        keep.extend(idx_c.tolist())
    keep = np.array(sorted(keep), dtype=np.int64)
    np.savez(os.path.join(a.out, tag + '_preds.npz'),
             logits=logits.numpy(), prob=prob.numpy(), y=y.numpy(), pred=pred.numpy(),
             x=ds.x[keep], x_idx=keep,
             classes=np.array(classes, dtype=object))

    print('=== {} ==='.format(a.ckpt))
    print('test accuracy: {:.4f}  error rate: {:.4f}  ({} images)'.format(acc, 1 - acc, len(y)))
    print('mean confidence: {:.4f}'.format(conf.mean()))
    print('per-class recall:', {c['cn']: round(c['recall'], 4) for c in per_class})
    print('saved ->', os.path.join(a.out, tag + '_metrics.json'))
    if log_file:
        print('日志已写入:', log_file)
        close_log()


if __name__ == '__main__':
    main()
