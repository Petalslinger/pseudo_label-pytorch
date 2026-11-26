#!coding:utf-8
"""从真实运行产物里提取报告需要的全部数字，落成 report_data.json。

用法:
    python resnet18/scripts/extract_report_data.py --run resnet18/output/runs/pseudo_ep150 --tag pseudo_ep150

输出:
    resnet18/output/report_data.json
"""
import argparse
import io
import json
import os
import sys

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='resnet18/output/runs/pseudo_ep150')
    ap.add_argument('--tag', default='pseudo_ep150')
    ap.add_argument('--eval', default='resnet18/output/eval')
    ap.add_argument('--out', default='resnet18/output/report_data.json')
    a = ap.parse_args()

    from make_figures import load_run
    d = load_run(a.run)

    def series(name):
        return [[int(e), float(v)] for e, v in d.get(name, [])]

    data = {
        'tag': a.tag,
        'run': a.run,
        'series': {
            'train_epoch_loss': series('train_epoch_loss'),
            'train_labeled_loss': series('train_labeled_loss'),
            'train_unlabeled_loss': series('train_unlabeled_loss'),
            'train_epoch_accuracy': series('train_epoch_accuracy'),
            'test_epoch_loss': series('test_epoch_loss'),
            'test_epoch_accuracy': series('test_epoch_accuracy'),
            'unlabeled_weight': series('unlabeled_weight'),
        },
    }

    acc = d.get('test_epoch_accuracy', [])
    loss = d.get('test_epoch_loss', [])
    trloss = d.get('train_epoch_loss', [])
    uloss = d.get('train_unlabeled_loss', [])
    alpha = d.get('unlabeled_weight', [])

    data['n_epochs'] = int(len(acc))
    if len(acc):
        best_i = int(max(range(len(acc)), key=lambda i: acc[i][1]))
        data['best'] = {
            'epoch': int(acc[best_i][0]),
            'test_acc': float(acc[best_i][1]),
            'test_loss': float(loss[best_i][1]) if best_i < len(loss) else None,
        }
        data['final'] = {
            'epoch': int(acc[-1][0]),
            'test_acc': float(acc[-1][1]),
            'test_loss': float(loss[-1][1]) if len(loss) else None,
            'train_loss': float(trloss[-1][1]) if len(trloss) else None,
            'unlabeled_loss': float(uloss[-1][1]) if len(uloss) else None,
            'alpha': float(alpha[-1][1]) if len(alpha) else None,
        }

    # 关键节点
    marks = {}
    for want in (0, 30, 60, 100, 120, 149):
        for i, (e, v) in enumerate(acc):
            if int(e) == want:
                marks[str(want)] = {
                    'epoch': int(e),
                    'test_acc': float(v),
                    'test_loss': float(loss[i][1]) if i < len(loss) else None,
                    'train_loss': float(trloss[i][1]) if i < len(trloss) else None,
                    'unlabeled_loss': float(uloss[i][1]) if i < len(uloss) else None,
                    'alpha': float(alpha[i][1]) if i < len(alpha) else None,
                }
                break
    data['milestones'] = marks

    # 分阶段统计（alpha=0 阶段 / alpha 爬升阶段 / alpha 满阶段）
    def phase_stats(lo, hi):
        vals = [v for e, v in acc if lo <= int(e) <= hi]
        if not vals:
            return None
        return {
            'n': len(vals),
            'mean': float(sum(vals) / len(vals)),
            'max': float(max(vals)),
            'min': float(min(vals)),
            'last': float(vals[-1]),
        }
    data['phases'] = {
        'warmup_0_29': phase_stats(0, 29),
        'ramp_30_99': phase_stats(30, 99),
        'full_100_149': phase_stats(100, 149),
    }

    # 评估结果
    mpath = os.path.join(a.eval, a.tag + '_metrics.json')
    if os.path.exists(mpath):
        with io.open(mpath, encoding='utf-8') as f:
            m = json.load(f)
        data['eval'] = {
            'accuracy': m.get('accuracy'),
            'error_rate': m.get('error_rate'),
            'mean_confidence': m.get('mean_confidence'),
            'per_class': m.get('per_class'),
            'confusion_matrix': m.get('confusion_matrix'),
            'confidence_bins': m.get('confidence_bins'),
        }
    else:
        data['eval'] = None

    with io.open(a.out, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print('written', a.out)
    print('  epochs =', data['n_epochs'])
    if 'best' in data:
        print('  best   = {:.2f}% @ epoch {}'.format(
            data['best']['test_acc'] * 100, data['best']['epoch']))
    if 'final' in data:
        print('  final  = {:.2f}% @ epoch {}'.format(
            data['final']['test_acc'] * 100, data['final']['epoch']))
    if data.get('eval'):
        print('  eval   = {:.4f}'.format(data['eval']['accuracy']))


if __name__ == '__main__':
    main()
