#!coding:utf-8
"""画报告用的图：训练曲线、混淆矩阵、预测样例。

    python make_figures.py --runs output/runs/lenet_pseudo_ep80 \
                           --eval output/eval --tag lenet_pseudo_ep80

产物（写到 output/figs/）：
    fig_curves.png       (a) 训练/测试损失 (b) 测试正确率 (c) 伪标签权重 alpha
    fig_confusion.png    行归一化混淆矩阵
    fig_samples.png      2x6 预测样例：上排预测正确，下排预测错误

图不依赖 tensorboard 包：直接解析 runs/<tag>/ 下的事件文件。
"""
import argparse
import json
import os
import sys

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))

# Windows 自带 SimHei / Microsoft YaHei；Linux 服务器上通常一个都没有，
# 写死字体名会让所有中文变成豆腐块。先扫一遍系统字体，没有就整体切英文。
CJK_CANDIDATES = [
    'SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi',
    'Noto Sans CJK SC', 'Noto Sans SC', 'Source Han Sans SC',
    'WenQuanYi Zen Hei', 'WenQuanYi Micro Hei',
]


def _pick_cjk():
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in CJK_CANDIDATES:
        if name in have:
            return name
    return None


_CJK = _pick_cjk()
if _CJK:
    plt.rcParams['font.sans-serif'] = [_CJK] + plt.rcParams['font.sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
else:
    print('[warn] 系统里没有中文字体，图上标签用英文')


def L(zh, en):
    """有中文字体用中文，没有就用英文。"""
    return zh if _CJK else en


def _split_spec(spec):
    """把 `路径:标题` 拆成 (路径, 标题)。

    只在最后一个冒号且冒号后面不含路径分隔符时才拆——否则 Windows 的
    `D:\\runs\\a` 会被自己的盘符冒号劈开。
    """
    head, sep, tail = spec.rpartition(':')
    if sep and head and ('/' not in tail and '\\' not in tail):
        return head, tail
    return spec, ''


# ---------------------------------------------------------------- 读事件文件
def read_scalars(run_dir):
    """解析 tensorboard 事件文件，返回 {tag: [(step, value), ...]}。"""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(run_dir, size_guidance={'scalars': 0})
    ea.Reload()
    out = {}
    for tag in ea.Tags().get('scalars', []):
        out[tag] = [(e.step, e.value) for e in ea.Scalars(tag)]
    return out


def series(scalars, key):
    pts = scalars.get(key, [])
    if not pts:
        return [], []
    xs, ys = zip(*pts)
    return list(xs), list(ys)


# ---------------------------------------------------------------- 各张图
def plot_curves(scalars, out_path, title):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6))

    ax = axes[0]
    for key, lab, style in (('train_epoch_loss', L('训练', 'train'), '-'),
                            ('test_epoch_loss', L('测试', 'test'), '--')):
        x, y = series(scalars, key)
        if x:
            ax.plot(x, y, style, label=lab, linewidth=1.4)
    ax.set_xlabel(L('epoch', 'epoch'))
    ax.set_ylabel(L('损失', 'loss'))
    ax.set_title('(a) ' + L('损失曲线', 'Loss'))
    ax.legend()
    ax.grid(alpha=.3)

    ax = axes[1]
    x, y = series(scalars, 'test_epoch_accuracy')
    if x:
        ax.plot(x, [v * 100 for v in y], '-', color='tab:green', linewidth=1.4,
                label=L('测试正确率', 'test acc'))
    xt, yt = series(scalars, 'train_epoch_accuracy')
    if xt:
        ax.plot(xt, [v * 100 for v in yt], '--', color='tab:orange', linewidth=1.2,
                label=L('训练正确率（有标签部分）', 'train acc (labeled)'))
    ax.set_xlabel(L('epoch', 'epoch'))
    ax.set_ylabel('%')
    ax.set_title('(b) ' + L('正确率曲线', 'Accuracy'))
    ax.legend()
    ax.grid(alpha=.3)

    ax = axes[2]
    x, y = series(scalars, 'unlabeled_weight')
    if x:
        ax.plot(x, y, '-', color='tab:red', linewidth=1.4)
    ax.set_xlabel(L('epoch', 'epoch'))
    ax.set_ylabel(r'$\alpha$')
    ax.set_title(r'(c) ' + L('伪标签权重', 'pseudo-label weight') + r' $\alpha(t)$')
    ax.grid(alpha=.3)

    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print('saved', out_path)


def plot_confusion(metrics, out_path, title):
    cm = np.asarray(metrics['confusion_matrix'], dtype=float)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    labels = [c['cn'] if _CJK else c['class'] for c in metrics['per_class']]

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel(L('预测', 'predicted'))
    ax.set_ylabel(L('真实', 'true'))
    ax.set_title('{}  acc={:.2%}'.format(title, metrics['accuracy']), fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cmn[i, j] > 0.005:
                ax.text(j, i, '{:.0f}'.format(cmn[i, j] * 100), ha='center', va='center',
                        fontsize=6.5, color='white' if cmn[i, j] > 0.55 else 'black')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print('saved', out_path)


def plot_history(metrics_path, out_path, title):
    """每类 precision/recall 的分组柱状图，比看表格直观。"""
    with open(metrics_path, encoding='utf-8') as f:
        m = json.load(f)
    pc = m['per_class']
    labels = [c['cn'] if _CJK else c['class'] for c in pc]
    prec = [c['precision'] for c in pc]
    rec = [c['recall'] for c in pc]
    idx = np.arange(len(labels))
    w = 0.38

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.bar(idx - w / 2, prec, w, label='Precision', color='tab:blue')
    ax.bar(idx + w / 2, rec, w, label='Recall', color='tab:orange')
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(L('比例', 'ratio'))
    ax.set_title('{}  acc={:.2%}'.format(title, m['accuracy']), fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=.3)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)      # 给斜排的类名留位置，不然会被裁掉
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print('saved', out_path)


def plot_samples(preds_path, metrics, out_path, title):
    z = np.load(preds_path, allow_pickle=True)
    x, y, pred = z['x'], z['y'], z['pred']
    classes = [str(c) for c in z['classes']]
    cn = {c['class']: c['cn'] for c in metrics['per_class']}

    def name(i):
        return cn.get(classes[i], classes[i]) if _CJK else classes[i]

    # preds 里只有前 2000 张图存了原图，索引要限制在这个范围内
    n_img = len(x)
    right = np.where(pred == y)[0]
    right = right[right < n_img]
    wrong = np.where(pred != y)[0]
    wrong = wrong[wrong < n_img]
    rng = np.random.default_rng(0)
    picks_r = rng.choice(right, min(6, len(right)), replace=False) if len(right) else []
    picks_w = rng.choice(wrong, min(6, len(wrong)), replace=False) if len(wrong) else []

    fig, axes = plt.subplots(2, 6, figsize=(10.5, 4.6))
    for row, (idxs, tag) in enumerate(((picks_r, L('预测正确', 'correct')),
                                       (picks_w, L('预测错误', 'wrong')))):
        for col in range(6):
            ax = axes[row, col]
            ax.axis('off')
            if col >= len(idxs):
                continue
            i = int(idxs[col])
            ax.imshow(x[i])
            ax.set_title('{} / {}'.format(name(int(y[i])), name(int(pred[i]))), fontsize=7)
            if col == 0:
                ax.text(-0.15, 0.5, tag, transform=ax.transAxes, rotation=90,
                        va='center', ha='right', fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.35)      # 上下两排的标题别压到上一排的图上
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print('saved', out_path)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True,
                   help='一个或多个 runs/<tag> 目录；也可以写成 路径:标题')
    p.add_argument('--eval', default=os.path.join(HERE, 'output', 'eval'))
    p.add_argument('--tag', default=None, help='要画混淆矩阵/样例的 eval tag，默认取第一个 run')
    p.add_argument('--out', default=os.path.join(HERE, 'output', 'figs'))
    a = p.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)

    # 曲线：多个 run 画在同一张图上，方便和基线对比
    all_series = []
    for spec in a.runs:
        path, title = _split_spec(spec)
        if not os.path.isdir(path):
            print('[warn] 跳过不存在的 run:', path)
            continue
        all_series.append((title or os.path.basename(path.rstrip('/\\')), read_scalars(path)))
    if not all_series:
        print('没有可用的 run 目录')
        return 1

    if len(all_series) == 1:
        plot_curves(all_series[0][1], os.path.join(a.out, 'fig_curves.png'), all_series[0][0])
    else:
        # 多 run：逐条叠加，用不同颜色
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6))
        for name, sc in all_series:
            x, y = series(sc, 'train_epoch_loss')
            if x:
                axes[0].plot(x, y, label=name, linewidth=1.2)
            x, y = series(sc, 'test_epoch_accuracy')
            if x:
                axes[1].plot(x, [v * 100 for v in y], label=name, linewidth=1.2)
            x, y = series(sc, 'unlabeled_weight')
            if x:
                axes[2].plot(x, y, label=name, linewidth=1.2)
        for ax, t in zip(axes, ('(a) ' + L('训练损失', 'train loss'),
                                '(b) ' + L('测试正确率', 'test accuracy'),
                                r'(c) ' + L('伪标签权重', 'alpha') + r' $\alpha(t)$')):
            ax.set_xlabel(L('epoch', 'epoch'))
            ax.set_title(t)
            ax.grid(alpha=.3)
            ax.legend(fontsize=7)
        axes[1].set_ylabel('%')
        fig.tight_layout()
        path = os.path.join(a.out, 'fig_curves.png')
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print('saved', path)

    # 混淆矩阵与样例
    tag = a.tag or all_series[0][0]
    metrics_path = os.path.join(a.eval, tag + '_metrics.json')
    if os.path.exists(metrics_path):
        with open(metrics_path, encoding='utf-8') as f:
            m = json.load(f)
        plot_confusion(m, os.path.join(a.out, 'fig_confusion.png'), tag)
        plot_history(metrics_path, os.path.join(a.out, 'fig_per_class.png'), tag)
        preds = os.path.join(a.eval, tag + '_preds.npz')
        if os.path.exists(preds):
            plot_samples(preds, m, os.path.join(a.out, 'fig_samples.png'), tag)
    else:
        print('[warn] 没有评估结果，跳过混淆矩阵/样例:', metrics_path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
