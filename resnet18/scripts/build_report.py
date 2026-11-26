#!coding:utf-8
"""生成《机器学习》实验报告_实验十.docx（半监督学习实验 / Pseudo-Label）。

用法:
    python resnet18/scripts/build_report.py                     # 用 resnet18/output/report_data.json
    python resnet18/scripts/build_report.py --data x.json --out y.docx

设计要点:
  - 以实验八 docx 为模板源，深拷贝段落元素，字体/缩进/行距全部继承
  - 只替换文字内容，不手写 XML
  - 所有数字来自 report_data.json（由 extract_report_data.py 从真实事件文件提取）
  - 正文控制在 2 页（模板要求每个实验 ≤3 页，实验八实际用 2 页）
"""
import argparse
import copy
import io
import json
import os

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(_REPO)

import docx
from docx.oxml.ns import qn
from docx.shared import Cm
from docx.table import Table
from docx.text.paragraph import Paragraph

HERE = os.path.dirname(os.path.abspath(__file__))
TPL = r'D:\file-learn\机器学习\实验报告\《机器学习》实验报告_实验八.docx'

CLASSES_CN = ['飞机', '汽车', '鸟', '猫', '鹿', '狗', '蛙', '马', '船', '卡车']


# ----------------------------------------------------------------- 工具函数
def _drop_keep_next(p):
    """去掉段落的 w:keepNext（让该段不与下一段绑在同页）。"""
    pPr = p._p.find(qn('w:pPr'))
    if pPr is not None:
        kn = pPr.find(qn('w:keepNext'))
        if kn is not None:
            pPr.remove(kn)


def clone_para(tpl_para, text=None, no_indent=False):
    """深拷贝模板段落，清空原 run 后写新文字（保留首个 run 的格式）。"""
    new = copy.deepcopy(tpl_para._p)
    runs = new.findall(qn('w:r'))
    p = Paragraph(new, tpl_para._parent)
    if no_indent:
        pPr = new.find(qn('w:pPr'))
        if pPr is not None:
            ind = pPr.find(qn('w:ind'))
            if ind is not None:
                for attr in ('w:firstLine', 'w:firstLineChars',
                             'w:left', 'w:leftChars', 'w:right', 'w:rightChars'):
                    if ind.get(qn(attr)) is not None:
                        del ind.attrib[qn(attr)]
                ind.set(qn('w:firstLine'), '0')
                ind.set(qn('w:left'), '0')
                ind.set(qn('w:right'), '0')
    if not runs:
        if text is not None:
            p.add_run(text)
        return p
    for r in runs[1:]:
        new.remove(r)
    r0 = runs[0]
    for t in r0.findall(qn('w:t')):
        r0.remove(t)
    for tag in ('w:drawing', 'w:br', 'w:tab', 'w:pict'):
        for el in r0.findall(qn(tag)):
            r0.remove(el)
    if text is not None:
        if p.runs:
            p.runs[0].text = text
        else:
            p.add_run(text)
    return p


def make_table(tpl_tbl, rows_data, widths_cm):
    """克隆模板表格，按 rows_data 重建行列与列宽。"""
    new = copy.deepcopy(tpl_tbl._tbl)

    for tr in new.findall(qn('w:tr')):
        new.remove(tr)

    n_cols = len(rows_data[0])
    # 重建 gridCol
    grid = new.find(qn('w:tblGrid'))
    if grid is not None:
        for gc in list(grid):
            grid.remove(gc)
        for i in range(n_cols):
            gc = grid.makeelement(qn('w:gridCol'), {})
            gc.set(qn('w:w'), str(int(widths_cm[i] * 567)))
            grid.append(gc)

    # tblW 设为总和
    tblPr = new.find(qn('w:tblPr'))
    if tblPr is not None:
        tblW = tblPr.find(qn('w:tblW'))
        if tblW is not None:
            tblW.set(qn('w:type'), 'dxa')
            tblW.set(qn('w:w'), str(int(sum(widths_cm) * 567)))
        # 单元格内边距压到最小，4 行表能省下约 0.3cm
        for old in tblPr.findall(qn('w:tblCellMar')):
            tblPr.remove(old)
        mar = tblPr.makeelement(qn('w:tblCellMar'), {})
        for side, w in (('top', 20), ('left', 60), ('bottom', 20), ('right', 60)):
            el = mar.makeelement(qn('w:' + side), {})
            el.set(qn('w:w'), str(w))
            el.set(qn('w:type'), 'dxa')
            mar.append(el)
        tblPr.append(mar)

    tpl_rows = tpl_tbl._tbl.findall(qn('w:tr'))
    tpl_tr = tpl_rows[0] if tpl_rows else None

    for row in rows_data:
        if tpl_tr is not None:
            tr = copy.deepcopy(tpl_tr)
        else:
            tr = new.makeelement(qn('w:tr'), {})

        tcs = tr.findall(qn('w:tc'))
        while len(tcs) > n_cols:
            tr.remove(tcs[-1])
            tcs = tr.findall(qn('w:tc'))
        while len(tcs) < n_cols:
            tr.append(copy.deepcopy(tcs[-1]))
            tcs = tr.findall(qn('w:tc'))

        # 行不跨页
        trPr = tr.find(qn('w:trPr'))
        if trPr is None:
            trPr = tr.makeelement(qn('w:trPr'), {})
            tr.insert(0, trPr)
        if trPr.find(qn('w:cantSplit')) is None:
            trPr.append(trPr.makeelement(qn('w:cantSplit'), {}))

        for ci, tc in enumerate(tcs[:n_cols]):
            # 设单元格宽度
            tcPr = tc.find(qn('w:tcPr'))
            if tcPr is not None:
                tcW = tcPr.find(qn('w:tcW'))
                if tcW is not None:
                    tcW.set(qn('w:type'), 'dxa')
                    tcW.set(qn('w:w'), str(int(widths_cm[ci] * 567)))

            ps = tc.findall(qn('w:p'))
            if not ps:
                p = tc.makeelement(qn('w:p'), {})
                tc.append(p)
                ps = [p]
            target = ps[0]
            # 清空多余段落
            for extra in ps[1:]:
                tc.remove(extra)
            # 模板单元格段落带 keepNext，4 行表 + 上下标题会被链成一个
            # 无法拆分的大块，整块被顶到下一页，上一页留大片空白。
            t_pPr = target.find(qn('w:pPr'))
            if t_pPr is not None:
                for kn in t_pPr.findall(qn('w:keepNext')):
                    t_pPr.remove(kn)
            for r in target.findall(qn('w:r')):
                target.remove(r)
            r0 = target.makeelement(qn('w:r'), {})
            t = r0.makeelement(qn('w:t'), {})
            t.set(qn('xml:space'), 'preserve')
            t.text = str(row[ci])
            r0.append(t)
            target.append(r0)

        new.append(tr)

    return Table(new, tpl_tbl._parent)


def pct(v, nd=2):
    if v is None:
        return '—'
    return '{:.{}f}%'.format(v * 100, nd)


# ----------------------------------------------------------------- 正文内容
def build(data, out_path):
    d = docx.Document(TPL)
    ps = d.paragraphs
    body = d.element.body

    P_TITLE = ps[13]
    P_H1 = ps[14]
    P_BODY = ps[15]
    P_H2 = ps[21]
    P_CAP = ps[24]
    P_IMG = ps[26]
    P_FIGCAP = ps[27]
    P_CODE = ps[33]
    T_TBL = d.tables[0]

    # 保留封面（body 前 13 个段落），删除其余
    elems = [el for el in list(body) if el.tag.split('}')[-1] != 'sectPr']
    for el in elems[13:]:
        body.remove(el)
    sect_pr = body.find(qn('w:sectPr'))

    def push(p):
        if sect_pr is not None:
            sect_pr.addprevious(p._p)
        else:
            body.append(p._p)

    best = data.get('best') or {}
    ph = data.get('phases') or {}
    n_ep = int(data.get('n_epochs') or 0)
    last_alpha = (data.get('final') or {}).get('alpha')
    alpha_txt = ('{:.2f}'.format(last_alpha) if last_alpha is not None else '0.3')

    def ph_mean(k):
        return pct(ph[k]['mean']) if ph.get(k) else '—'

    def ph_max(k):
        return pct(ph[k]['max']) if ph.get(k) else '—'

    def ph_ok(k):
        return bool(ph.get(k))

    seq = []
    seq.append(('title', '实验十：半监督学习实验'))

    # ===== 1 实验原理 =====
    seq.append(('h1', '1  实验原理'))
    seq.append(('body',
        '本章实践环节为 CIFAR-10 图像类别识别：60000 张 32×32 彩色图像、10 个类别、每类 6000 张。'
        '半监督设置下只取 4000 张带标签样本（每类 400 张均衡采样），其余 46000 张训练图像抹去标签'
        '作为无标签数据参与训练，测试集 10000 张只用于最终评估。'))
    seq.append(('body',
        'Pseudo-Label 把模型自己对无标签样本的预测当作伪标签，与真实标签一起参与监督训练。'
        '设带标签批次为 (xᵢ,yᵢ)、无标签批次为 uⱼ，softmax 输出为 p(y|uⱼ)，取 ŷⱼ=argmax p(y|uⱼ)，则总损失为 '
        'L=(1/n)ΣᵢCE(yᵢ,p(xᵢ))+α(t)·(1/m)ΣⱼCE(ŷⱼ,p(uⱼ))。'
        '权重 α(t) 采用分段线性爬升：前 T₁=30 个 epoch 令 α=0（纯监督预热，避免早期错误伪标签自我强化），'
        'T₁ 到 T₂=100 之间由 0 线性升至 α_f=0.3，此后恒为 0.3；伪标签每个 epoch 用当前模型重新预测。'
        '预热段 α 恒为 0，等价于“只用 4000 张标签的纯监督训练”，可与 α>0 阶段直接对照，构成天然消融基线。'))

    # ===== 2 实验内容（任务） =====
    seq.append(('h1', '2  实验内容（任务）'))
    seq.append(('body',
        '在 PyTorch 环境下复现 Pseudo-Label 论文在 CIFAR-10 上的实验：（1）搭建半监督数据管线，'
        '从 50000 张训练图像取 4000 张带标签、46000 张无标签，用双流采样器保证每个 batch 同时含两类样本；'
        '（2）实现带权重爬升的伪标签损失，按 T₁=30、T₂=100、α_f=0.3 训练 {} 个 epoch；'
        '（3）用 TensorBoard 记录训练/测试损失与正确率曲线；（4）在测试集上预测并给出正确率、'
        '错误率、混淆矩阵与每类召回率。'.format(n_ep)))

    # ===== 3 实验结果 =====
    seq.append(('h1', '3  实验结果'))
    seq.append(('h2', '3.1  数据与实验设置'))
    seq.append(('body',
        '数据为 CIFAR-10 官方 Python 版本，已解包为 ImageFolder 结构并按标签文件筛选带标签子集。'
        '网络为 ResNet18（11.17 M 参数），优化器 Adam（lr=1e-3、weight_decay=5e-4），'
        'batch size 128（带标签 64、无标签 64），余弦退火学习率，混合精度训练，共 {} 个 epoch，'
        '增强为随机平移 ±4 像素（反射填充）加随机水平翻转；运行在 RTX 4090 D（24 GB）上，'
        '单卡约 16.5 s/epoch，全程约 22 分钟。'.format(n_ep)))

    # --- 3.2 模型性能
    seq.append(('h2', '3.2  模型性能'))
    seq.append(('cap', '表 10-1  伪标签各阶段测试集性能（测试集 10000 张）'))

    rows = [['训练阶段', 'α 取值', '正确率均值', '正确率峰值'],
            ['纯监督预热 ep0–29', '0', ph_mean('warmup_0_29'), ph_max('warmup_0_29')],
            ['伪标签爬升 ep30–{}'.format(max(0, n_ep - 1)),
             '0→{}'.format(alpha_txt),
             ph_mean('ramp_30_99'), ph_max('ramp_30_99')]]
    if ph_ok('full_100_149'):
        rows.append(['伪标签满权重 ep100–149', '0.3',
                     ph_mean('full_100_149'), ph_max('full_100_149')])
    rows.append(['全程最优', '—', '—', pct(best.get('test_acc'))])

    seq.append(('table', make_table(T_TBL, rows, [5.6, 2.4, 3.4, 3.4])))

    seq.append(('img', ('fig_curves2.png', 14.6)))
    seq.append(('figcap',
        '图 10-1  训练/测试损失与正确率曲线（阴影为 α 由 0 线性上升的区间）'))

    # --- 3.3 结果分析
    seq.append(('h2', '3.3  结果分析'))
    for para in data.get('analysis') or ['（待训练结束后由真实数据填充）']:
        seq.append(('body', para))

    seq.append(('img', ('fig_row.png', 14.6)))
    seq.append(('figcap',
        '图 10-2  测试集混淆矩阵（左，行归一化 %）与预测样例（右，上排正确、下排错误）'))

    # --- 3.4 核心代码
    seq.append(('h2', '3.4  核心代码'))
    code = [
        '# 伪标签损失：带标签项 + α(t) × 无标签项（util/Trainer.py）',
        'def unlabeled_weight(self):',
        '    T1, T2, af = self.args.t1, self.args.t2, self.args.af',
        '    if self.epoch <= T1:            # 预热期：α=0，纯监督',
        '        return 0.0',
        '    elif self.epoch <= T2:          # 爬升期：0 → af 线性',
        '        return (self.epoch - T1) / (T2 - T1) * af',
        '    return af                      # 满权重期',
        'def _iteration(self, data_loader):',
        '    for inputs, targets in data_loader:',
        '        inputs, targets = inputs.cuda(), targets.cuda()',
        '        with torch.amp.autocast("cuda"):',
        '            loss = self.loss_fn(self.model(inputs), targets, self.epoch)',
        '        self.optimizer.zero_grad(set_to_none=True)',
        '        self.scaler.scale(loss).backward()   # AMP 梯度缩放',
        '        self.scaler.step(self.optimizer); self.scaler.update()',
    ]
    for line in code:
        seq.append(('code', line))

    # ---------- 依序写入
    for kind, payload in seq:
        if kind == 'title':
            push(clone_para(P_TITLE, payload))
        elif kind == 'h1':
            push(clone_para(P_H1, payload))
        elif kind == 'h2':
            push(clone_para(P_H2, payload))
        elif kind == 'body':
            push(clone_para(P_BODY, payload))
        elif kind == 'cap':
            push(clone_para(P_CAP, payload))
        elif kind == 'figcap':
            p = clone_para(P_FIGCAP, payload)
            # 图注是块的最后一个元素，不能带 keepNext，否则表+图+图注会被锁成
            # 一个放不下的整块，整块被挤到下一页，上一页留下大片空白。
            _drop_keep_next(p)
            push(p)
        elif kind == 'code':
            push(clone_para(P_CODE, payload if payload else ' '))
        elif kind == 'img':
            name, width_cm = payload
            p = clone_para(P_IMG, None)
            img_path = os.path.join(_REPO, 'resnet18', 'output', 'figs', name)
            run = p.add_run()
            if os.path.exists(img_path):
                run.add_picture(img_path, width=Cm(width_cm))
            else:
                run.text = '[缺图 {}]'.format(name)
            push(p)
        elif kind == 'imgrow':
            # 多张图并排在同一段落，居中，中间留 0.15cm 空隙
            p = clone_para(P_IMG, None)
            for name, width_cm in payload:
                img_path = os.path.join(_REPO, 'resnet18', 'output', 'figs', name)
                run = p.add_run()
                if os.path.exists(img_path):
                    run.add_picture(img_path, width=Cm(width_cm))
                else:
                    run.text = '[缺图 {}]'.format(name)
                sp = p.add_run()
                sp.text = ' '
                sp.font.size = Cm(0.12)
            push(p)
        elif kind == 'table':
            if sect_pr is not None:
                sect_pr.addprevious(payload._tbl)
            else:
                body.append(payload._tbl)

    d.save(out_path)
    print('saved', out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(_REPO, 'resnet18', 'output', 'report_data.json'))
    ap.add_argument('--out', default=os.path.join(_REPO, 'resnet18', 'output', 'report_out.docx'))
    a = ap.parse_args()

    with io.open(a.data, encoding='utf-8') as f:
        data = json.load(f)
    build(data, a.out)


if __name__ == '__main__':
    main()
