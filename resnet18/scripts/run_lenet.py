#!coding:utf-8
"""用 LeNet 变体跑 CIFAR-10 半监督实验的启动器。

**本文件不改动仓库里的任何现有脚本**，只是在进程内先把新架构注册进
`architectures.arch.arch` 字典，再原样转交给原有的入口函数。

用法（都在项目根目录执行）：

    # 训练（等价于 run_cifar10_pseudo.py，只是换了 backbone）
    python resnet18/scripts/run_lenet.py train --epochs 80 --tag lenet_ep80 \\
        --datadir data-local/images/cifar/cifar10/by-image

    # 评估
    python resnet18/scripts/run_lenet.py eval resnet18/output/ckpt_lenet_ep80/model_best.pth \\
        --arch lenet_cifar --tag lenet_ep80 \\
        --datadir data-local/images/cifar/cifar10/by-image

    # 查看可选架构与参数量
    python resnet18/scripts/run_lenet.py list

训练/评估脚本原有的参数全部透传，只是 `--arch` 的默认值换成了 lenet_cifar。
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

# 关键：注册必须早于任何用到 arch 表的调用
import arch_register  # noqa: F401  （副作用：往 arch dict 里加键）

DEFAULT_ARCH = 'lenet_cifar'


def _with_default_arch(argv):
    """如果用户没显式给 --arch，补上 lenet_cifar。

    这样 run_lenet.py 和 run_cifar10_pseudo.py 的参数完全兼容，
    区别只有默认 backbone。
    """
    if '--arch' in argv or '-a' in argv:
        return argv
    # 插在子命令名之后、其余参数之前都可以，argparse 不关心顺序
    return argv + ['--arch', DEFAULT_ARCH]


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        print(__doc__)
        return 0

    cmd = sys.argv[1]

    if cmd == 'list':
        arch_register.describe()
        print('\n可用的 --arch 取值：')
        for k in ('lenet', 'lenet_cifar_small', 'lenet_cifar'):
            print('  ', k)
        return 0

    rest = _with_default_arch(sys.argv[2:])

    if cmd == 'train':
        import run_cifar10_pseudo as runner
        sys.argv = ['run_lenet.py'] + rest
        runner.main()
        return 0

    if cmd == 'eval':
        import evaluate as ev
        sys.argv = ['run_lenet.py'] + rest
        ev.main()
        return 0

    print('未知子命令: {}\n'.format(cmd))
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main())
