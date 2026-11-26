#!coding:utf-8
"""为报告生成图：figsize 直接按 docx 插入宽度设定，1:1 映射，字号不被缩放。

输出:
    resnet18/output/figs/fig_curves2.png   (a) 损失 (b) 正确率     14.6cm x ~3.9cm
    resnet18/output/figs/fig_cm.png        混淆矩阵                 6.0cm x ~4.9cm
    resnet18/output/figs/fig_samples.png   2x6 预测样例              8.4cm x ~4.0cm

关键：docx 插入宽度 W cm => figsize 宽 = W/2.54 inch，dpi=300，
Word 里 1:1 显示，fontsize 写 6pt 渲染出来就是 6pt。
"""
import argparse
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

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


# ---------------------------------------------------------------- 中文字体
# Windows 自带 SimHei / Microsoft YaHei，Linux 服务器（AutoDL 等）通常一个都没有，
# 直接写死字体名会让所有中文变成豆腐块（Glyph missing from font DejaVu Sans）。
# 这里先扫一遍系统里能用的中文字体，实在没有就整体切英文，保证图永远可读。
CJK_CANDIDATES = [
    'SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi',           # Windows
    'Noto Sans CJK SC', 'Noto Sans SC', 'Noto Serif CJK SC',  # Linux / Google
    'Source Han Sans SC', 'Source Han Sans CN',               # Adobe
    'WenQuanYi Zen Hei', 'WenQuanYi Micro Hei',               # 文泉驿
    'AR PL UMing CN', 'AR PL UKai CN',                        # 文鼎
    'Droid Sans Fallback', 'Heiti SC', 'STHeiti',             # 其他
]


def _pick_cjk_font():
    """返回系统里第一个可用的中文字体名，找不到返回 None。"""
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in CJK_CANDIDATES:
        if name in have:
            return name
    return None


_CJK = _pick_cjk_font()
_force = (os.environ.get('FIG_LANG') or '').strip().lower()
if _force in ('en', 'english'):
    _CJK = None
    print('FIG_LANG=en，强制英文标签')
elif _force in ('zh', 'cn', 'chinese') and not _CJK:
    print('[warn] FIG_LANG=zh 但系统没有中文字体，仍用英文')

if _CJK:
    plt.rcParams['font.sans-serif'] = [_CJK, 'DejaVu Sans']
    ZH = True
    print('中文字体:', _CJK)
else:
    # 没有任何中文字体：全部标签走英文，避免输出一堆缺字警告和豆腐块
    ZH = False
    if _force not in ('en', 'english'):
        print('[warn] 系统没有中文字体，图内文字改用英文')
        print('       想用中文可执行: apt-get install -y fonts-wqy-zenhei')
        print('       然后 rm -rf ~/.cache/matplotlib 重跑本脚本')

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.linewidth'] = 0.6

CLASSES_CN = ['飞机', '汽车', '鸟', '猫', '鹿', '狗', '蛙', '马', '船', '卡车']
CLASSES_EN = ['airplane', 'automobile', 'bird', 'cat', 'deer',
              'dog', 'frog', 'horse', 'ship', 'truck']
CLASSES = CLASSES_CN if ZH else CLASSES_EN


def T(zh, en):
    """中英双写：有中文字体用中文，没有就用英文。"""
    return zh if ZH else en


FS = 6.0          # 轴标签
FS_T = 6.5        # 子图标题

CM_W, CM_H = 6.0, 4.9       # cm
SMP_W, SMP_H = 8.4, 4.0     # cm
CUR_W, CUR_H = 14.6, 1.12   # cm (figsize 高，bbox_inches 会再裁)
ROW_W, ROW_H = 14.6, 3.3    # cm 混淆矩阵 + 样例并排


def _style(ax, lw=0.6):
    ax.grid(alpha=0.25, lw=0.4)
    ax.tick_params(labelsize=FS - 0.5, length=1.6, pad=1.2, width=0.5)
    for sp in ax.spines.values():
        sp.set_linewidth(lw)


def fig_curves(run_dir, out, t1=30, t2=100):
    from make_figures import load_run
    d = load_run(run_dir)
    fig, axes = plt.subplots(1, 2, figsize=(CUR_W / 2.54, CUR_H / 2.54))
    fig.subplots_adjust(left=0.152, right=0.986, top=0.845, bottom=0.185, wspace=0.30)

    ax = axes[0]
    ax.axvspan(t1, t2, color='#ffe0b2', alpha=0.40, lw=0, zorder=0)
    if 'train_epoch_loss' in d:
        e, v = d['train_epoch_loss'].T
        ax.plot(e, v, color='#1f77b4', lw=0.8, label=T('训练', 'train'))
    if 'test_epoch_loss' in d:
        e, v = d['test_epoch_loss'].T
        ax.plot(e, v, color='#ff7f0e', lw=0.8, ls='--', label=T('测试', 'test'))
    ax.set_xlabel('epoch', fontsize=FS, labelpad=1)
    # 注意：图只有 1.3cm 高，轴高约 0.87cm≈25pt，旋转后的 ylabel 文字长度不能超过
    # 这个高度，否则 bbox_inches='tight' 仍会把文字裁掉。用 2~3 个汉字最稳。
    ax.set_ylabel(T('损失', 'loss'), fontsize=FS, labelpad=1.5)
    ax.set_title(T('(a) 训练与测试损失', '(a) train / test loss'), fontsize=FS_T, pad=2)
    ax.legend(fontsize=FS - 0.6, frameon=False, loc='center right',
              handlelength=1.4, borderpad=0.15, labelspacing=0.25)
    _style(ax)

    ax = axes[1]
    ax.axvspan(t1, t2, color='#ffe0b2', alpha=0.40, lw=0, zorder=0)
    if 'test_epoch_accuracy' in d:
        e, v = d['test_epoch_accuracy'].T
        ax.plot(e, v * 100, color='#2ca02c', lw=0.9,
                label=T('测试集', 'test'), zorder=3)
    if 'train_epoch_accuracy' in d:
        e, v = d['train_epoch_accuracy'].T
        ax.plot(e, v * 100, color='#1f77b4', lw=0.65, alpha=0.75,
                label=T('训练集', 'train'), zorder=2)
    ax.set_xlabel('epoch', fontsize=FS, labelpad=1)
    ax.set_ylabel(T('正确率', 'acc (%)'), fontsize=FS, labelpad=1.5)
    ax.set_title(T('(b) 训练与测试正确率', '(b) train / test accuracy'),
                 fontsize=FS_T, pad=2)
    ax.legend(fontsize=FS - 0.6, frameon=False, loc='lower right',
              handlelength=1.4, borderpad=0.15, labelspacing=0.25)
    ax.annotate(T('α: 0→0.3', 'α: 0→0.3'), xy=((t1 + t2) / 2, 0.04),
                xycoords=('data', 'axes fraction'),
                ha='center', va='bottom', fontsize=FS - 0.9, color='#8a5a00')
    _style(ax)

    p = os.path.join(out, 'fig_curves2.png')
    fig.savefig(p, dpi=300, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    print('saved', p)


def fig_row(metrics_path, preds_path, out, n=12, datadir=None):
    """混淆矩阵（左）+ 预测样例（右）合成一张图，避免 docx 段落换行。"""
    if not (os.path.exists(metrics_path) and os.path.exists(preds_path)):
        print('[warn] 缺 eval 结果')
        return None
    with open(metrics_path, encoding='utf-8') as f:
        m = json.load(f)
    cm = np.array(m['confusion_matrix'], dtype=float)
    cm = cm / cm.sum(axis=1, keepdims=True) * 100

    z = np.load(preds_path, allow_pickle=True)
    x, y, pred, prob = z['x'], z['y'], z['pred'], z['prob']
    conf = prob.max(1)

    # npz 里的 x 可能只存了部分原图（早期版本存前 2000 张，而那 2000 张
    # 正好全是 airplane+automobile 两类）。给了 --datadir 就直接从磁盘读
    # 完整测试集，保证任何索引都能取到原图。
    if datadir:
        from util.fastdata import ArrayFolder
        full = ArrayFolder(datadir, train=False)
        if len(full) == len(y):
            x = full.x
        else:
            print('[warn] datadir 样本数 {} != 预测数 {}，仍用 npz 里的图'
                  .format(len(full), len(y)))
    n_img = len(x)
    rng = np.random.RandomState(0)

    def pick_correct(pool, k):
        """每个真实类别取一张，保证覆盖不同类别。"""
        out = []
        for c in range(10):
            cand = [i for i in pool if int(y[i]) == c]
            if cand:
                out.append(int(rng.choice(cand)))
            if len(out) >= k:
                break
        return out

    def pick_wrong(pool, k):
        """按 (真实, 预测) 混淆对分组，每对取一张，优先取最常见的混淆对。"""
        by_pair = {}
        for i in pool:
            by_pair.setdefault((int(y[i]), int(pred[i])), []).append(int(i))
        pairs = sorted(by_pair, key=lambda p: -len(by_pair[p]))
        out = []
        for p in pairs:
            out.append(int(rng.choice(by_pair[p])))
            if len(out) >= k:
                break
        return out

    # 只在"有原图"的索引里挑样例
    have = np.arange(min(n_img, len(y)))
    cp = have[pred[have] == y[have]]
    wp = have[pred[have] != y[have]]
    k = min(n // 2, len(cp), len(wp))
    top = pick_correct(cp, k)
    bot = pick_wrong(wp, k)
    k = min(len(top), len(bot))
    idx = np.array(top[:k] + bot[:k])
    print('  正确样例:', [(CLASSES_CN[int(y[i])], CLASSES_CN[int(pred[i])]) for i in top[:k]])
    print('  错误样例:', [(CLASSES_CN[int(y[i])], CLASSES_CN[int(pred[i])]) for i in bot[:k]])
    fig = plt.figure(figsize=(ROW_W / 2.54, ROW_H / 2.54))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.42],
                          left=0.088, right=0.998, top=0.885, bottom=0.125,
                          wspace=0.185)

    # 左：混淆矩阵（不放格子数字，靠色块 + 坐标标签，字号才能放大到可读）
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=100, aspect='auto',
                   interpolation='nearest')
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(CLASSES, fontsize=4.8, rotation=45, ha='right',
                       rotation_mode='anchor')
    ax.set_yticklabels(CLASSES, fontsize=4.8)
    ax.tick_params(length=0, pad=1.0)
    ax.set_xlabel(T('预测类别', 'predicted'), fontsize=FS - 0.8, labelpad=1.0)
    ax.set_ylabel(T('真实类别', 'true'), fontsize=FS - 0.8, labelpad=1.0)
    cb = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.018,
                      ticks=[0, 25, 50, 75, 100])
    cb.ax.tick_params(labelsize=4.0, length=1.0, pad=0.8)
    cb.outline.set_linewidth(0.35)
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
    ax.set_title(T('(a) 混淆矩阵（行归一化 %）', '(a) confusion matrix (row %)'),
                 fontsize=FS - 0.3, pad=2)

    # 右：2×k 样例
    # 标题只放预测类别，不放置信度：这个模型极度过度自信（82.6% 的样本
    # softmax 最大概率 > 0.999），12 张图全写 "100%" 反而像 bug，
    # 置信度校准单独在正文里讨论。
    sub = gs[0, 1].subgridspec(2, k, wspace=0.06, hspace=0.42)
    for t, i in enumerate(idx):
        a = fig.add_subplot(sub[t // k, t % k])
        a.imshow(np.clip(x[i] / 255.0, 0, 1), interpolation='nearest')
        ok = pred[i] == y[i]
        col = '#1a7f37' if ok else '#c0392b'
        a.set_title(('预测' if ZH else 'pred ') + CLASSES[int(pred[i])],
                    fontsize=4.0, color=col, pad=1.2)
        a.set_xlabel(('真' if ZH else 'true ') + CLASSES[int(y[i])],
                     fontsize=3.6, color=col, labelpad=0.4)
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_linewidth(0.5)
            sp.set_edgecolor(col)
    # 右半区标题用 ax 覆盖
    fig.text(0.60, 0.985,
             T('(b) 预测样例（上排正确、下排错误）',
               '(b) samples (top: correct, bottom: wrong)'),
             fontsize=FS - 0.3, ha='center', va='top')

    p = os.path.join(out, 'fig_row.png')
    fig.savefig(p, dpi=300, bbox_inches='tight', pad_inches=0.008)
    plt.close(fig)
    print('saved', p)
    return m.get('accuracy')


def fig_cm(metrics_path, out):
    if not (metrics_path and os.path.exists(metrics_path)):
        print('[warn] 缺', metrics_path)
        return None
    with open(metrics_path, encoding='utf-8') as f:
        m = json.load(f)
    cm = np.array(m['confusion_matrix'], dtype=float)
    cm = cm / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(CM_W / 2.54, CM_H / 2.54))
    fig.subplots_adjust(left=0.175, right=0.995, top=0.985, bottom=0.20)
    im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=100, aspect='auto',
                   interpolation='nearest')
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] >= 1:
                ax.text(j, i, '{:.0f}'.format(cm[i, j]), ha='center',
                        va='center', fontsize=3.4,
                        color='white' if cm[i, j] > 55 else '#222222')
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(CLASSES, fontsize=4.4, rotation=42, ha='right',
                       rotation_mode='anchor')
    ax.set_yticklabels(CLASSES, fontsize=4.4)
    ax.tick_params(length=0, pad=1.0)
    ax.set_xlabel(T('预测类别', 'predicted'), fontsize=FS - 0.5, labelpad=1)
    ax.set_ylabel(T('真实类别', 'true'), fontsize=FS - 0.5, labelpad=1)
    cb = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.02,
                      ticks=[0, 25, 50, 75, 100])
    cb.ax.tick_params(labelsize=4.0, length=1.0, pad=0.8)
    cb.outline.set_linewidth(0.4)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)

    p = os.path.join(out, 'fig_cm.png')
    fig.savefig(p, dpi=300, bbox_inches='tight', pad_inches=0.01)
    plt.close(fig)
    print('saved', p)
    return m.get('accuracy')


def fig_samples(preds_path, out, n=12):
    if not os.path.exists(preds_path):
        print('[warn] 缺', preds_path)
        return
    z = np.load(preds_path, allow_pickle=True)
    x, y, pred, prob = z['x'], z['y'], z['pred'], z['prob']
    conf = prob.max(1)
    n_avail = len(x)
    y, pred, conf = y[:n_avail], pred[:n_avail], conf[:n_avail]

    rng = np.random.RandomState(0)
    correct_pool = np.where(pred == y)[0]
    wrong_pool = np.where(pred != y)[0]
    k = min(n // 2, len(correct_pool), len(wrong_pool))
    idx = np.concatenate([rng.choice(correct_pool, k, replace=False),
                          rng.choice(wrong_pool, k, replace=False)])

    fig, axes = plt.subplots(2, k, figsize=(SMP_W / 2.54, SMP_H / 2.54))
    fig.subplots_adjust(left=0.006, right=0.994, top=0.855, bottom=0.085,
                        wspace=0.07, hspace=0.42)
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(np.clip(x[i] / 255.0, 0, 1), interpolation='nearest')
        ok = pred[i] == y[i]
        col = '#1a7f37' if ok else '#c0392b'
        ax.set_title('{} {:.0%}'.format(CLASSES[int(pred[i])], conf[i]),
                     fontsize=4.4, color=col, pad=1.2)
        ax.set_xlabel(('真' if ZH else 'true ') + CLASSES[int(y[i])],
                      fontsize=4.0, color=col, labelpad=0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
            sp.set_edgecolor(col)

    p = os.path.join(out, 'fig_samples.png')
    fig.savefig(p, dpi=300, bbox_inches='tight', pad_inches=0.01)
    plt.close(fig)
    print('saved', p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='resnet18/output/runs/pseudo_ep150')
    ap.add_argument('--eval', default='resnet18/output/eval')
    ap.add_argument('--tag', default='pseudo_ep150')
    ap.add_argument('--out', default='resnet18/output/figs')
    ap.add_argument('--datadir', default=None,
                    help='测试集目录；给了就从磁盘读完整原图，'
                         '样例不会被 npz 里只存的前 2000 张限制')
    ap.add_argument('--t1', type=int, default=30)
    ap.add_argument('--t2', type=int, default=100)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    fig_curves(a.run, a.out, a.t1, a.t2)
    fig_row(os.path.join(a.eval, a.tag + '_metrics.json'),
            os.path.join(a.eval, a.tag + '_preds.npz'), a.out,
            datadir=a.datadir)


if __name__ == '__main__':
    main()
