#!coding:utf-8
"""测 GPU 侧每 step 耗时，找出还能不能压。

对比 4 种配置（各跑 30 step，去掉前 10 step 预热）：
    A 当前配置        bs128, NCHW, AMP
    B 大 batch        bs256, NCHW, AMP
    C channels_last   bs128, NHWC, AMP
    D B+C             bs256, NHWC, AMP

注意：会占用 GPU 约 40 秒，正在跑的训练会略微变慢。
"""
import os
import sys
import time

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

# 与 main.py 保持一致，否则测出来的数不代表真实训练
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

WARMUP, STEPS = 10, 30


def bench(bs, channels_last, amp=True, model_name='resnet18'):
    net = arch[model_name](10).cuda()
    if channels_last:
        net = net.to(memory_format=torch.channels_last)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    scaler = torch.amp.GradScaler('cuda') if amp else None

    x = torch.randn(bs, 3, 32, 32, device='cuda')
    if channels_last:
        x = x.to(memory_format=torch.channels_last)
    y = torch.randint(0, 10, (bs,), device='cuda')

    def one():
        with torch.amp.autocast('cuda', enabled=amp):
            loss = crit(net(x), y)
        opt.zero_grad(set_to_none=True)
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()

    for _ in range(WARMUP):
        one()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(STEPS):
        one()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / STEPS
    del net, opt, x, y
    torch.cuda.empty_cache()
    return dt * 1000, bs / dt


def main():
    if not torch.cuda.is_available():
        print('无 GPU')
        return 1
    print('GPU:', torch.cuda.get_device_name(0))
    print('torch:', torch.__version__, ' cudnn:', torch.backends.cudnn.version())
    print('AMP 默认状态:', torch.is_autocast_enabled())

    cfgs = [
        ('A 当前 bs128 NCHW AMP', 128, False, True, 'resnet18'),
        ('B 大batch bs256 NCHW AMP', 256, False, True, 'resnet18'),
        ('C bs128 NHWC AMP', 128, True, True, 'resnet18'),
        ('D bs256 NHWC AMP', 256, True, True, 'resnet18'),
        ('E bs128 NCHW 无AMP', 128, False, False, 'resnet18'),
        ('F LeNet bs128 AMP', 128, False, True, 'lenet'),
    ]
    base = None
    print('\n{:<26} {:>10} {:>12} {:>8}'.format('配置', 'ms/step', 'img/s', '相对A'))
    print('-' * 62)
    for name, bs, cl, amp, m in cfgs:
        try:
            ms, ips = bench(bs, cl, amp, m)
            if base is None:
                base = ms
            print('{:<26} {:>10.2f} {:>12.0f} {:>8}'.format(
                name, ms, ips, '{:.2f}x'.format(base / ms)))
        except Exception as e:
            print('{:<26} 失败: {}'.format(name, e))

    print('\n[读法]')
    print('  相对A > 1 表示比当前配置快多少倍')
    print('  每 epoch 708 个训练 step，乘 ms/step 即该 epoch 的纯 GPU 训练时间')
    return 0


if __name__ == '__main__':
    sys.exit(main())
