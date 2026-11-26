#!coding:utf-8
"""把 tensorboardX 事件文件与评估结果画成报告用图。

用法：
    python resnet18/scripts/make_figures.py --runs resnet18/output/runs/pseudo_ep150_resnet18 \
        --eval resnet18/output/eval --out resnet18/output/figs
"""
import argparse
import glob
import os
import sys

# Windows 下 anaconda 的 MKL 与 matplotlib 自带的 OpenMP 运行时会重复加载，
# 不设这个变量会直接抛 "OMP: Error #15" 把进程干掉。
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                                        # scripts/：logutil、make_figures 等
sys.path.insert(0, os.path.dirname(_HERE))                       # resnet18/：main.py util/ architectures/
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))      # 仓库根：data-local/

# 所有相对路径（data-local/、resnet18/output/）都按"在仓库根目录执行"写的；
# 脚本搬到 resnet18/scripts/ 之后，先把自己切到仓库根，命令行用法保持不变。
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(_REPO)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 200

CLASSES_CN = ['飞机', '汽车', '鸟', '猫', '鹿', '狗', '蛙', '马', '船', '卡车']


# ---------------------------------------------------------------- 事件文件解析
def read_events(path):
    """解析 TFRecord 格式的 tensorboard 事件文件。

    每条记录 = uint64 长度(8B) + 长度CRC(4B) + payload + 数据CRC(4B)。
    """
    from tensorboardX.proto.event_pb2 import Event
    tags = {}
    with open(path, 'rb') as f:
        data = f.read()
    pos, n = 0, len(data)
    while pos + 12 <= n:
        length = int.from_bytes(data[pos:pos + 8], 'little')
        pos += 12                                   # 8B 长度 + 4B 长度 CRC
        if length <= 0 or pos + length + 4 > n:
            break
        payload = data[pos:pos + length]
        pos += length + 4                           # payload + 4B 数据 CRC
        ev = Event()
        try:
            ev.ParseFromString(payload)
        except Exception:
            continue
        if ev.HasField('summary'):
            for v in ev.summary.value:
                if v.HasField('simple_value'):
                    tags.setdefault(v.tag, []).append((ev.step, v.simple_value))
    return tags


def load_run(run_dir):
    out = {}
    for fp in sorted(glob.glob(os.path.join(run_dir, 'events.out.tfevents.*'))):
        for tag, pts in read_events(fp).items():
            out.setdefault(tag, []).extend(pts)
    return {k: np.array(sorted(v), dtype=float) for k, v in out.items()}


# ---------------------------------------------------------------- 图 1：训练曲线
def fig_curves(runs, out):
    """左：loss 曲线（train/test）；右：accuracy 曲线。多条 run 叠加。"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    styles = [('-', 'o'), ('--', 's'), ('-.', '^')]
    for i, (label, data) in enumerate(runs.items()):
        ls, mk = styles[i % len(styles)]
        if 'train_epoch_loss' in data:
            e, v = data['train_epoch_loss'].T
            axes[0].plot(e, v, ls, color='C{}'.format(i), label='{} 训练'.format(label), lw=1.6)
        if 'test_epoch_loss' in data:
            e, v = data['test_epoch_loss'].T
            axes[0].plot(e, v, ls, color='C{}'.format(i), alpha=0.65,
                         label='{} 测试'.format(label), lw=1.2)
        if 'test_epoch_accuracy' in data:
            e, v = data['test_epoch_accuracy'].T
            axes[1].plot(e, v * 100, ls, color='C{}'.format(i), label=label, lw=1.6)
    axes[0].set_xlabel('epoch')
    axes[0].set_ylabel('交叉熵损失')
    axes[0].set_title('(a) 损失曲线')
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel('epoch')
    axes[1].set_ylabel('测试集正确率 (%)')
    axes[1].set_title('(b) 测试集正确率曲线')
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(out, 'fig_curves.png')
    fig.savefig(p, bbox_inches='tight')
    plt.close(fig)
    print('saved', p)


# ---------------------------------------------------------------- 图 2：混淆矩阵
def fig_confusion(metrics_path, out, tag):
    import json
    with open(metrics_path, encoding='utf-8') as f:
        m = json.load(f)
    cm = np.array(m['confusion_matrix'], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(CLASSES_CN, fontsize=8)
    ax.set_yticklabels(CLASSES_CN, fontsize=8)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, '{:.0f}'.format(cmn[i, j] * 100), ha='center', va='center',
                    fontsize=7, color='white' if cmn[i, j] > 0.5 else '#333')
    ax.set_xlabel('预测类别')
    ax.set_ylabel('真实类别')
    ax.set_title('混淆矩阵（行归一化，单位 %）\n总体正确率 {:.2%}'.format(m['accuracy']), fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    p = os.path.join(out, 'fig_confusion_{}.png'.format(tag))
    fig.savefig(p, bbox_inches='tight')
    plt.close(fig)
    print('saved', p)


# ---------------------------------------------------------------- 图 3：预测样例
def fig_samples(preds_path, out, tag, n=12):
    z = np.load(preds_path, allow_pickle=True)
    x, y, pred, prob = z['x'], z['y'], z['pred'], z['prob']
    conf = prob.max(1)
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2470, 0.2435, 0.2616])

    # npz 里只存了前 N 张原图，抽样必须限制在这个范围内
    n_avail = len(x)
    y, pred, conf = y[:n_avail], pred[:n_avail], conf[:n_avail]

    rng = np.random.RandomState(0)
    correct_pool = np.where(pred == y)[0]
    wrong_pool = np.where(pred != y)[0]
    k = min(n // 2, len(correct_pool), len(wrong_pool))
    idx = np.concatenate([rng.choice(correct_pool, k, replace=False),
                          rng.choice(wrong_pool, k, replace=False)])

    fig, axes = plt.subplots(2, k, figsize=(2.2 * k, 6.4), layout='constrained')
    for ax, i in zip(axes.ravel(), idx):
        img = np.clip(x[i] / 255.0, 0, 1)
        ax.imshow(img)
        ok = pred[i] == y[i]
        ax.set_title('预测 {}\n置信度 {:.0%}'.format(CLASSES_CN[pred[i]], conf[i]),
                     fontsize=8, color='#1a7f37' if ok else '#c0392b', pad=4)
        ax.set_xlabel('真实 {}'.format(CLASSES_CN[y[i]]), fontsize=8,
                      color='#1a7f37' if ok else '#c0392b')
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle('测试集预测样例（上排预测正确，下排预测错误）', fontsize=10)
    p = os.path.join(out, 'fig_samples_{}.png'.format(tag))
    fig.savefig(p, bbox_inches='tight')
    plt.close(fig)
    print('saved', p)


# ---------------------------------------------------------------- 图 4：置信度
def fig_confidence(metrics_path, out, tag):
    import json
    with open(metrics_path, encoding='utf-8') as f:
        m = json.load(f)
    bins = [b for b in m['confidence_bins'] if b['n'] > 0]
    labels = [b['range'] for b in bins]
    accs = [b['acc'] * 100 for b in bins]
    cnts = [b['n'] for b in bins]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    xs = np.arange(len(bins))
    ax.bar(xs, accs, color='#4c72b0', alpha=0.85, width=0.6)
    for i, (a_, c_) in enumerate(zip(accs, cnts)):
        ax.text(i, a_ + 1.5, '{:.1f}%\n(n={})'.format(a_, c_), ha='center', fontsize=7)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel('模型最大 softmax 概率区间')
    ax.set_ylabel('该区间内的正确率 (%)')
    ax.set_ylim(0, 112)
    ax.set_title('伪标签置信度与正确率的关系（测试集 {} 张）'.format(m['n_test']), fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    p = os.path.join(out, 'fig_confidence_{}.png'.format(tag))
    fig.savefig(p, bbox_inches='tight')
    plt.close(fig)
    print('saved', p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', default=[], help='run_dir:label 形式')
    ap.add_argument('--eval', default='resnet18/output/eval')
    ap.add_argument('--eval-tag', default=None)
    ap.add_argument('--out', default='resnet18/output/figs')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    runs = {}
    for spec in a.runs:
        # 支持 "dir:label" 或 "dir=label"；Windows 盘符里的 ":" 不算分隔符
        d, label = spec, ''
        for sep in (':', '='):
            if sep in spec:
                head, _, tail = spec.rpartition(sep)
                if head and not (len(head) == 1 and head.isalpha()):  # 排除 "D:" 这类盘符
                    d, label = head, tail
                    break
        label = label or os.path.basename(os.path.normpath(d))
        data = load_run(d)
        if not data:
            print('  [warn] {} 里没读到任何事件，检查路径: {}'.format(label, d))
        runs[label] = data
        for k in sorted(runs[label]):
            print('  {:12s} {:26s} n={}'.format(label, k, len(runs[label][k])))
    if runs:
        fig_curves(runs, a.out)

    tag = a.eval_tag
    mpath = os.path.join(a.eval, tag + '_metrics.json') if tag else None
    if mpath and os.path.exists(mpath):
        fig_confusion(mpath, a.out, tag)
        fig_confidence(mpath, a.out, tag)
        ppath = os.path.join(a.eval, tag + '_preds.npz')
        if os.path.exists(ppath):
            fig_samples(ppath, a.out, tag)


if __name__ == '__main__':
    main()
