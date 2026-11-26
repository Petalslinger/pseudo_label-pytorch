#!coding:utf-8
"""训练监视器：轮询 TensorBoard 事件文件，输出 epoch 级进度与关键节点告警。

用法:
    python resnet18/scripts/monitor.py --run resnet18/output/runs/pseudo_ep150 --epochs 150 [--interval 60]

行为:
  - 每 --interval 秒重新解析事件文件
  - 只在出现新 epoch 时打印一行
  - epoch 达到 T1/T2 或训练结束时打印醒目的里程碑
  - 训练结束（epoch 数达到目标 或 进程消失）后自动退出
"""
import argparse
import io
import os
import sys
import time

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


def load(run_dir):
    from make_figures import load_run
    return load_run(run_dir)


def fmt(v, pct=False):
    if v is None:
        return '  --  '
    return '{:5.1f}%'.format(v * 100) if pct else '{:6.3f}'.format(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='resnet18/output/runs/pseudo_ep150')
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--interval', type=float, default=60)
    ap.add_argument('--t1', type=int, default=30)
    ap.add_argument('--t2', type=int, default=100)
    args = ap.parse_args()

    seen = 0
    best_acc, best_ep = 0.0, -1
    milestones = set()
    stall_since, last_best = None, 0.0

    print('[monitor] run={} target_epochs={} interval={}s'.format(
        args.run, args.epochs, args.interval), flush=True)
    print('[monitor] {:>5s} {:>8s} {:>8s} {:>8s} {:>8s} {:>7s}'.format(
        'epoch', 'test_acc', 'best', 'test_loss', 'uloss', 'alpha'), flush=True)

    while True:
        try:
            d = load(args.run)
        except Exception as e:
            print('[monitor] 读取失败: {}'.format(e), flush=True)
            time.sleep(args.interval)
            continue

        acc = d.get('test_epoch_accuracy', [])
        loss = d.get('test_epoch_loss', [])
        uloss = d.get('train_unlabeled_loss', [])
        alpha = d.get('unlabeled_weight', [])
        n = len(acc)

        if n > seen:
            for i in range(seen, n):
                a = acc[i][1]
                l = loss[i][1] if i < len(loss) else None
                u = uloss[i][1] if i < len(uloss) else None
                al = alpha[i][1] if i < len(alpha) else None
                if a > best_acc:
                    best_acc, best_ep = a, int(acc[i][0])
                print('[monitor] {:>5d} {:>8s} {:>8s} {:>8s} {:>8s} {:>7s}'.format(
                    int(acc[i][0]), fmt(a, True), fmt(best_acc, True),
                    fmt(l), fmt(u), fmt(al)), flush=True)

                ep = int(acc[i][0])
                if ep == args.t1 and 't1' not in milestones:
                    milestones.add('t1')
                    print('[monitor] >>> 里程碑: epoch {} 达到 T1，alpha 开始从 0 上升'.format(ep), flush=True)
                if ep == args.t2 and 't2' not in milestones:
                    milestones.add('t2')
                    print('[monitor] >>> 里程碑: epoch {} 达到 T2，alpha 已升满'.format(ep), flush=True)
                if ep >= 100 and ep % 25 == 0 and ep not in milestones:
                    milestones.add(ep)
                    print('[monitor] >>> 里程碑: epoch {}  当前 best={:.2f}% (ep {})'.format(
                        ep, best_acc * 100, best_ep), flush=True)
            seen = n
            last_best = best_acc

        # 停滞检测：best 连续 20 epoch 没刷新
        if seen > 20 and best_ep >= 0 and (seen - 1 - best_ep) >= 20 and 'stall' not in milestones:
            milestones.add('stall')
            print('[monitor] >>> 告警: best acc 已 {} 个 epoch 未刷新（best={:.2f}% @ ep{}）'.format(
                seen - 1 - best_ep, best_acc * 100, best_ep), flush=True)

        if n >= args.epochs:
            print('[monitor] === 训练完成 ===', flush=True)
            print('[monitor] 总 epoch: {}  best test acc: {:.2f}% (epoch {})'.format(
                n, best_acc * 100, best_ep), flush=True)
            break

        time.sleep(args.interval)


if __name__ == '__main__':
    main()
