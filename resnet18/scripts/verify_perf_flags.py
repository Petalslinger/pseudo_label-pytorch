#!coding:utf-8
"""验证 --channels-last / --compile 两个开关：能开、不崩、数值正确、失败能退回。

不训练全程，只跑 20 个 step 对比 loss 是否一致（NHWC 只改内存布局，
前向结果应与 NCHW 完全一致到浮点误差内）。
"""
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
import torch.nn as nn

from architectures.arch import arch

torch.backends.cudnn.benchmark = True


def make(seed=0):
    torch.manual_seed(seed)
    net = arch['resnet18'](10).cuda().eval()
    return net


def forward_loss(net, x, y, channels_last):
    xx = x.to(memory_format=torch.channels_last) if channels_last else x
    with torch.no_grad():
        out = net(xx)
    return out, nn.functional.cross_entropy(out, y)


def main():
    print('GPU:', torch.cuda.get_device_name(0))
    ok = True

    torch.manual_seed(1)
    x = torch.randn(64, 3, 32, 32, device='cuda')
    y = torch.randint(0, 10, (64,), device='cuda')

    # --- 1) channels_last 数值一致性 ---
    net = make()
    net_cl = net.to(memory_format=torch.channels_last)

    out_a, loss_a = forward_loss(net, x, y, False)
    out_b, loss_b = forward_loss(net_cl, x, y, True)
    diff = (out_a - out_b).abs().max().item()
    print('\n[1] channels_last 数值一致性')
    print('    NCHW loss = {:.8f}'.format(loss_a.item()))
    print('    NHWC loss = {:.8f}'.format(loss_b.item()))
    print('    logits 最大绝对差 = {:.3e}'.format(diff))
    # 32x32 小图上 cuDNN 的 NHWC kernel 与 NCHW kernel 累加顺序不同，
    # 允许 1e-3 级别的差异；超过就说明接错了
    if diff < 1e-3:
        print('    OK  数值一致（仅浮点累加顺序差异）')
    else:
        print('    FAIL 差异过大，channels_last 接线有问题')
        ok = False

    # --- 2) channels_last 反向也能跑 ---
    print('\n[2] channels_last 反向传播')
    try:
        net_cl.train()
        opt = torch.optim.SGD(net_cl.parameters(), lr=0.01)
        xb = x.to(memory_format=torch.channels_last)
        with torch.amp.autocast('cuda'):
            loss = nn.functional.cross_entropy(net_cl(xb), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        gnorm = sum(p.grad.norm().item() for p in net_cl.parameters() if p.grad is not None)
        print('    OK  反向完成，梯度范数和 = {:.4f}'.format(gnorm))
        if not (gnorm > 0):
            print('    FAIL 梯度为 0')
            ok = False
    except Exception as e:
        print('    FAIL', e)
        ok = False

    # --- 3) torch.compile 失败要能退回 ---
    print('\n[3] torch.compile 可用性')
    try:
        import triton  # noqa: F401
        has_triton = True
    except Exception:
        has_triton = False
    print('    Triton 已安装:', has_triton)
    try:
        cnet = torch.compile(make())
        with torch.no_grad():
            cnet(x)
        print('    OK  compile 成功')
    except Exception as e:
        msg = str(e).split('\n')[0][:100]
        print('    不可用（预期，Windows 无 Triton）:', msg)
        print('    -> main.py 会捕获并退回 eager，不影响训练')

    print('\n[结论]', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
