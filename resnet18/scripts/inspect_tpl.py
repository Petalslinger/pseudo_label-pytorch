#!coding:utf-8
"""检查模板 docx 的段落结构（避免控制台编码问题，输出到文件）。"""
import io
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(_REPO)

import docx

OUT = sys.argv[1] if len(sys.argv) > 1 else 'resnet18/output/tpl_dump.txt'
SRC = sys.argv[2] if len(sys.argv) > 2 else r'D:\file-learn\机器学习\实验报告\《机器学习》实验报告_实验八.docx'

d = docx.Document(SRC)
lines = []
lines.append('段落 {} 表格 {} 图片 {} 节 {}'.format(
    len(d.paragraphs), len(d.tables), len(d.inline_shapes), len(d.sections)))

# 页面设置
for i, s in enumerate(d.sections):
    lines.append('节{}: 页宽{:.2f}cm 页高{:.2f}cm 左{:.2f} 右{:.2f} 上{:.2f} 下{:.2f}'.format(
        i, s.page_width.cm, s.page_height.cm, s.left_margin.cm,
        s.right_margin.cm, s.top_margin.cm, s.bottom_margin.cm))
    try:
        from docx.shared import Emu
        lines.append('  版心宽 {:.2f}cm'.format(
            Emu(s.page_width - s.left_margin - s.right_margin).cm))
    except Exception as e:
        lines.append('  版心宽 计算失败 {}'.format(e))

lines.append('\n===== 段落明细 =====')
for i, p in enumerate(d.paragraphs):
    pf = p.paragraph_format
    r0 = p.runs[0] if p.runs else None
    info = 'name={} size={} bold={}'.format(
        r0.font.name if r0 else None,
        (r0.font.size.pt if r0 and r0.font.size else None),
        r0.bold if r0 else None)
    ea = None
    if r0 is not None:
        try:
            rpr = r0._element.rPr
            if rpr is not None and rpr.rFonts is not None:
                ea = rpr.rFonts.get(
                    '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia')
        except Exception:
            pass
    lines.append('[{:2d}] align={} indent={} spacing={} keepNext={} pageBreak={} | {} | eastAsia={} | {}'.format(
        i, p.alignment,
        pf.first_line_indent.pt if pf.first_line_indent else None,
        pf.line_spacing, pf.keep_with_next, pf.page_break_before,
        info, ea, repr(p.text)))

lines.append('\n===== 表格明细 =====')
for ti, t in enumerate(d.tables):
    lines.append('表{}: {}行 x {}列  style={}'.format(
        ti, len(t.rows), len(t.columns), t.style.name if t.style else None))
    for ri, row in enumerate(t.rows):
        lines.append('  r{}: {}'.format(ri, [c.text for c in row.cells]))

lines.append('\n===== 图片明细 =====')
for si, sh in enumerate(d.inline_shapes):
    lines.append('图{}: type={} w={:.2f}cm h={:.2f}cm'.format(
        si, sh.type, sh.width.cm, sh.height.cm))

lines.append('\n===== 样式 =====')
for st in d.styles:
    try:
        if st.type is not None and st.name in ('Normal', 'Heading 1', 'Heading 2'):
            f = st.font
            lines.append('{}: name={} size={} bold={}'.format(
                st.name, f.name, f.size.pt if f.size else None, f.bold))
    except Exception:
        pass

with io.open(OUT, 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(lines))
print('written', OUT, len(lines), 'lines')
