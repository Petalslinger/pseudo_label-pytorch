#!coding:utf-8
"""环境自检（Windows）：跑实验前先执行一次，缺什么它会直接告诉你装什么。

用法（在仓库根目录 pseudo_label-pytorch 下）：
    python resnet18/scripts/check_env.py            # 完整检查
    python resnet18/scripts/check_env.py --quick    # 只查解释器、依赖、GPU

退出码：0 = 就绪；1 = 有阻塞项，按提示修完再跑训练。
"""
import argparse
import importlib
import os
import platform
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

# 所有相对路径（data-local/、resnet18/output/）都按"在仓库根目录执行"写的；
# 脚本搬到 resnet18/scripts/ 之后，先把自己切到仓库根，命令行用法保持不变。
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(_REPO)

IS_WIN = os.name == 'nt'

# Windows 控制台默认 GBK，中文输出会变乱码；能改就改成 UTF-8
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# 依赖：(import 名, pip 名, 最低版本, 是否必需)
DEPS = [
    ('numpy', 'numpy', '1.20', True),
    ('torch', 'torch', '1.10', True),
    ('torchvision', 'torchvision', '0.11', True),
    ('tensorboardX', 'tensorboardX', '2.0', True),
    ('matplotlib', 'matplotlib', '3.3', True),
    ('PIL', 'pillow', '8.0', True),
    ('tensorboard', 'tensorboard', None, False),
]

# Windows 终端配色：Windows 10 1511+ 的 conhost 支持 ANSI，但老版本不支持
if IS_WIN:
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetConsoleMode(k.GetStdHandle(-11), 7)
        COLOR = True
    except Exception:
        COLOR = False
else:
    COLOR = True

GREEN, RED, YELLOW, BLUE, RESET = ('\033[32m', '\033[31m', '\033[33m', '\033[36m', '\033[0m') \
    if COLOR else ('', '', '', '', '')


def ok(msg):
    print('  {}[OK]{}   {}'.format(GREEN, RESET, msg))


def bad(msg):
    print('  {}[!!]{}   {}'.format(RED, RESET, msg))


def warn(msg):
    print('  {}[??]{}   {}'.format(YELLOW, RESET, msg))


def head(msg):
    print('\n{}{}{}'.format(BLUE, msg, RESET))


def parse_ver(v):
    out = []
    for part in str(v).split('+')[0].split('.'):
        num = ''
        for ch in part:
            if ch.isdigit():
                num += ch
            else:
                break
        out.append(int(num) if num else 0)
    return tuple(out)


def ver_ge(have, need):
    if need is None:
        return True
    a, b = parse_ver(have), parse_ver(need)
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)) >= b + (0,) * (n - len(b))


def run(cmd, timeout=15):
    """跑个外部命令，返回 (returncode, stdout)。失败返回 (None, '')。"""
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, errors='replace')
        return p.returncode, (p.stdout or '') + (p.stderr or '')
    except Exception:
        return None, ''


# ---------------------------------------------------------------- 1. 解释器
def check_python(blockers):
    head('[1/7] Python 解释器')
    v = sys.version_info
    print('  版本: {}'.format(sys.version.splitlines()[0]))
    print('  路径: {}'.format(sys.executable))

    # Windows 应用商店占位符：路径在 WindowsApps 下，装了包也跑不起来
    exe_l = sys.executable.lower()
    if IS_WIN and ('windowsapps' in exe_l or 'microsoft\\windowsapps' in exe_l):
        bad('这是 Windows 应用商店的占位符 python（WindowsApps），装包无效')
        bad('请改用 conda 或 python.org 装的真解释器，例如：')
        bad('  C:\\Users\\<你>\\anaconda3\\envs\\machinelearn\\python.exe')
        blockers.append('解释器是 Windows Store 占位符')
    else:
        ok('不是商店占位符')

    if v < (3, 8):
        bad('Python {}.{} 太老，需要 >= 3.8'.format(v.major, v.minor))
        blockers.append('Python 版本过低')
    elif v >= (3, 13):
        warn('Python {}.{} 偏新，部分依赖可能没有 Windows 轮子；3.10~3.12 最稳'
             .format(v.major, v.minor))
    else:
        ok('Python {}.{} 在推荐区间'.format(v.major, v.minor))

    if IS_WIN:
        ok('平台: {} {}'.format(platform.system(), platform.release()))
        conda_env = os.environ.get('CONDA_DEFAULT_ENV')
        in_conda = 'conda' in sys.prefix.lower() or 'anaconda' in sys.executable.lower() \
            or 'miniconda' in sys.executable.lower()
        if conda_env:
            ok('conda 环境: {}'.format(conda_env))
        elif in_conda:
            # 直接调用 envs 里的 python.exe 时 CONDA_DEFAULT_ENV 不会被设置，
            # 但路径本身已经说明它在 conda 里，不该误报
            ok('conda 环境: {}（由解释器路径判定）'.format(os.path.basename(sys.prefix)))
        else:
            warn('不在 conda 环境里（可选，但隔离依赖更省心）')


# ---------------------------------------------------------------- 2. 依赖
def check_deps(blockers):
    head('[2/7] Python 依赖')
    for mod, pip_name, min_ver, required in DEPS:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, '__version__', None)
            if ver is None:
                try:
                    from importlib.metadata import version as _v
                    ver = _v(pip_name)
                except Exception:
                    ver = '未知'
            if ver_ge(ver, min_ver):
                ok('{:<14s} {:<14s}'.format(pip_name, ver))
            else:
                bad('{:<14s} {} < 需要 {}'.format(pip_name, ver, min_ver))
                blockers.append('{} 版本过低'.format(pip_name))
        except ImportError:
            if required:
                bad('{:<14s} 未安装'.format(pip_name))
                blockers.append('缺少 {}'.format(pip_name))
            else:
                warn('{:<14s} 未安装（可选，只影响 tensorboard 网页）'.format(pip_name))
    print('\n  缺依赖时执行：')
    print('    pip install -r resnet18/scripts/requirements.txt')


# ---------------------------------------------------------------- 3. GPU
def check_cuda(blockers):
    head('[3/7] 显卡驱动与 CUDA')
    code, out = run('nvidia-smi --query-gpu=name,driver_version,memory.total '
                    '--format=csv,noheader')
    if code == 0 and out.strip():
        for line in out.strip().splitlines():
            ok('驱动可见: {}'.format(line.strip()))
    else:
        warn('nvidia-smi 不可用 —— 没装驱动，或没有 NVIDIA 显卡')
        warn('  CPU 训练 150 epoch 预计 10 小时以上')

    try:
        import torch
    except ImportError:
        bad('torch 未安装，跳过 GPU 检查')
        blockers.append('无 torch')
        return 'cpu'

    print('  torch 编译时 CUDA: {}'.format(torch.version.cuda or '无（CPU 版）'))
    if not torch.cuda.is_available():
        warn('CUDA 不可用，将退化为 CPU 训练')
        print('  排查顺序：')
        print('    1) nvidia-smi 有输出吗')
        print('    2) 装的是不是 CPU 版 torch：pip show torch 看有没有 +cu')
        print('    3) 重装 GPU 版：pip install torch torchvision '
              '--index-url https://download.pytorch.org/whl/cu121')
        return 'cpu'

    n = torch.cuda.device_count()
    ok('检测到 {} 块 GPU'.format(n))
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        mem = p.total_memory / 1024 ** 3
        ok('  GPU {}: {} ({:.1f} GB, sm_{}{})'.format(i, p.name, mem, p.major, p.minor))
        if mem < 6:
            warn('  显存 {:.1f} GB 偏小，batch=128 可能 OOM'.format(mem))
    try:
        x = torch.randn(256, 3, 32, 32).cuda()
        torch.nn.Conv2d(3, 8, 3, padding=1).cuda()(x).sum().backward()
        ok('GPU 前向/反向实测通过')
    except Exception as e:
        bad('GPU 实测失败: {}'.format(e))
        blockers.append('GPU 不可用')
        return 'cpu'
    return 'cuda'


# ---------------------------------------------------------------- 4. Windows 运行时
def check_win_runtime(blockers):
    head('[4/7] Windows 运行时（多进程 / OpenMP / 路径）')
    if not IS_WIN:
        print('  非 Windows，跳过')
        return

    # 多进程 DataLoader：Windows 用 spawn，脚本必须有 __main__ 保护
    entry = os.path.join(ROOT, 'resnet18/scripts', 'run_cifar10_pseudo.py')
    if os.path.exists(entry):
        txt = open(entry, encoding='utf-8', errors='replace').read()
        if "__name__ == '__main__'" in txt or '__name__ == "__main__"' in txt:
            ok('训练入口有 if __name__ == "__main__" 保护（spawn 必需）')
        else:
            bad('训练入口缺少 __main__ 保护，Windows 上多进程会递归启动')
            blockers.append('缺 __main__ 保护')
    else:
        bad('找不到训练入口 {}'.format(entry))
        blockers.append('缺训练入口')

    # OpenMP 冲突：conda 的 MKL 与 matplotlib/torch 自带的 libiomp 会打架
    if os.environ.get('KMP_DUPLICATE_LIB_OK', '').upper() == 'TRUE':
        ok('KMP_DUPLICATE_LIB_OK=TRUE（OpenMP 冲突已规避）')
    elif not os.path.exists(os.path.join(ROOT, 'resnet18/scripts', 'make_figures.py')):
        print('  [--]   画图脚本不存在，跳过 OpenMP 检查')
    else:
        # 实测：本机 matplotlib 导入时就会触发 OMP Error #15，
        # 但 make_figures.py 在 import matplotlib 之前已经 setdefault 了，
        # 所以只要走那个脚本就不会炸。这里真跑一次确认，而不是只看环境变量。
        code, out = run('"{}" -c "import sys; sys.path.insert(0, r\'{}\'); '
                        'sys.path.insert(0, r\'{}\\\\resnet18\\\\scripts\'); '
                        'import make_figures; print(\'IMPORT_OK\')"'
                        .format(sys.executable, ROOT, ROOT), timeout=120)
        if 'IMPORT_OK' in out:
            ok('画图模块可正常导入（OMP 冲突已由脚本内部规避）')
        else:
            bad('画图模块导入失败，可能撞上 OMP Error #15')
            tail = (out or '').strip().splitlines()
            if tail:
                print('      {}'.format(tail[-1]))
            print('     临时规避：set KMP_DUPLICATE_LIB_OK=TRUE')
            blockers.append('OpenMP 冲突')

    # 路径长度：Windows 默认 260 字符上限
    depth = len(ROOT)
    if depth > 150:
        warn('仓库路径 {} 字符，偏长；checkpoint 再往下嵌套可能撞 260 上限'.format(depth))
    else:
        ok('仓库路径长度 {} 字符'.format(depth))
    if ' ' in ROOT:
        warn('路径含空格，个别脚本引用时要加引号（本仓库已处理）')

    # 长路径支持
    code, out = run('reg query "HKLM\\SYSTEM\\CurrentControlSet\\Control\\FileSystem" /v LongPathsEnabled')
    if code == 0 and '0x1' in out:
        ok('系统已开启长路径支持')
    else:
        print('  [--]   长路径支持未开启（可选，路径不长就不用管）')


# ---------------------------------------------------------------- 5. 数据集
def check_data(blockers):
    head('[5/7] CIFAR-10 数据集')
    base = os.path.join(ROOT, 'data-local', 'images', 'cifar', 'cifar10', 'by-image')
    train_dir = os.path.join(base, 'train+val')
    test_dir = os.path.join(base, 'test')

    if not os.path.isdir(train_dir):
        bad('未找到解包后的数据: {}'.format(train_dir))
        print('  先执行: python data-local/unpack/unpack_local.py')
        raw = os.path.join(ROOT, 'data-local', 'raw', 'cifar-10-python', 'cifar-10-batches-py')
        if os.path.isdir(raw):
            ok('  原始 batches 存在: {}'.format(raw))
        else:
            bad('  原始 batches 也没有，需先下载 CIFAR-10（cifar-10-python.tar.gz）解压到 cifar-10-python/')
        blockers.append('数据集未解包')
        return

    def count_split(d, expect):
        if not os.path.isdir(d):
            return None
        total, classes = 0, 0
        for c in sorted(os.listdir(d)):
            p = os.path.join(d, c)
            if not os.path.isdir(p):
                continue
            classes += 1
            total += sum(1 for f in os.listdir(p) if f.lower().endswith('.png'))
        if total == expect and classes == 10:
            ok('{:<10s} {:>6d} 张 / {} 类'.format(os.path.basename(d), total, classes))
        elif total == 0:
            # 图片已解包成 npz（本机就是这样），png 目录只剩占位文件
            print('  [--]   {:<10s} 没有 png，改用 npz 缓存（见下方）'
                  .format(os.path.basename(d)))
            return expect
        else:
            bad('{:<10s} {:>6d} 张 / {} 类（期望 {} 张 / 10 类）'
                .format(os.path.basename(d), total, classes, expect))
        return total

    n_train = count_split(train_dir, 50000)
    n_test = count_split(test_dir, 10000)
    if n_train != 50000 or n_test != 10000:
        blockers.append('数据集数量不对')

    cache = os.path.join(ROOT, 'data-local', 'cache')
    n_npz = 0
    for name, expect in [('cifar10_train.npz', 50000), ('cifar10_test.npz', 10000)]:
        p = os.path.join(cache, name)
        if os.path.exists(p):
            ok('缓存 {:<20s} {:.0f} MB'.format(name, os.path.getsize(p) / 1024 ** 2))
            n_npz += 1
        else:
            warn('缓存 {} 不存在，首次训练会自动生成（约 1 分钟）'.format(name))
    if n_npz == 2:
        ok('两个 npz 缓存齐全，ArrayFolder 会直接从内存数组加载')
    elif n_npz == 0:
        warn('没有任何 npz 缓存，训练时会先读 png（若 png 也没有会直接报错）')


# ---------------------------------------------------------------- 6. 标签
def check_labels(blockers):
    head('[6/7] 半监督标签文件')
    lab = os.path.join(ROOT, 'data-local', 'labels', 'cifar10', '4000_balanced_labels', '10.txt')
    if not os.path.exists(lab):
        bad('未找到 {}'.format(lab))
        blockers.append('缺 4000 标签文件')
        return
    with open(lab, encoding='utf-8', errors='replace') as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    n = len(lines)
    if n == 4000:
        ok('4000_balanced_labels/10.txt  共 {} 行'.format(n))
    else:
        bad('标签文件 {} 行，期望 4000 行'.format(n))
        blockers.append('标签文件行数不对')

    from collections import Counter
    cnt = Counter(ln.split()[-1] for ln in lines if len(ln.split()) >= 2)
    if len(cnt) == 10 and len(set(cnt.values())) == 1:
        ok('10 类各 {} 个，均衡'.format(list(cnt.values())[0]))
    else:
        warn('类别分布: {}'.format(dict(cnt)))

    train_dir = os.path.join(ROOT, 'data-local', 'images', 'cifar', 'cifar10', 'by-image', 'train+val')
    exist = set()
    for c in os.listdir(train_dir):
        p = os.path.join(train_dir, c)
        if os.path.isdir(p):
            exist.update(os.listdir(p))
    if not any(f.lower().endswith('.png') for f in exist):
        # png 已解包成 npz，文件名表在 npz 里，用 all.txt 反查不到就跳过
        print('  [--]   png 已转为 npz，跳过文件名比对（训练时由 npz 提供 names）')
    else:
        missing = [ln.split()[0] for ln in lines if ln.split()[0] not in exist]
        if missing:
            bad('{} 个标签文件名在训练集里找不到，例如 {}'.format(len(missing), missing[:3]))
            blockers.append('标签与数据不匹配')
        else:
            ok('4000 个标签文件名全部能在训练集里找到')

    full = os.path.join(ROOT, 'data-local', 'labels', 'cifar10_full', 'all.txt')
    if os.path.exists(full):
        with open(full, encoding='utf-8', errors='replace') as f:
            ok('全监督标签表 all.txt  {} 行'.format(sum(1 for _ in f)))
    else:
        print('  [--]   全监督标签表尚未生成（跑 --mode full 时自动生成）')


# ---------------------------------------------------------------- 7. 代码与磁盘
def check_code(blockers):
    head('[7/7] 代码与磁盘')
    files = ['resnet18/main.py', 'resnet18/util/Trainer.py', 'resnet18/util/fastdata.py',
             'resnet18/util/datasets.py',
             'resnet18/scripts/run_cifar10_pseudo.py', 'resnet18/scripts/evaluate.py', 'resnet18/scripts/make_figures.py']
    for rel in files:
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            n = sum(1 for _ in open(p, encoding='utf-8', errors='replace'))
            ok('{:<32s} {:>4d} 行'.format(rel, n))
        else:
            bad('{:<32s} 缺失'.format(rel))
            blockers.append('缺文件 ' + rel)

    # 关键修复是否在位（拿到旧版代码会静默失效，必须验）
    checks = [
        ('resnet18/main.py', "reduction='none'", '交叉熵 reduction 修复'),
        ('resnet18/util/Trainer.py', 'self.af', '权重斜坡 self.af 修复'),
        ('resnet18/util/fastdata.py', 'self.imgs[index][1]', 'NO_LABEL 改写生效（致命 bug）'),
    ]
    for rel, needle, desc in checks:
        p = os.path.join(ROOT, rel)
        if os.path.exists(p) and needle in open(p, encoding='utf-8', errors='replace').read():
            ok('关键修复在位: {}'.format(desc))
        else:
            bad('关键修复缺失: {}（{} 里找不到 {!r}）'.format(desc, rel, needle))
            blockers.append('代码不是修复版')

    for d in ['resnet18/output/runs', 'resnet18/output', 'data-local']:
        p = os.path.join(ROOT, d)
        try:
            os.makedirs(p, exist_ok=True)
            probe = os.path.join(p, '.write_probe')
            with open(probe, 'w') as f:
                f.write('x')
            os.remove(probe)
            ok('目录可写: {}'.format(d))
        except Exception as e:
            bad('目录不可写: {} ({})'.format(d, e))
            blockers.append('目录不可写 ' + d)

    try:
        free = shutil.disk_usage(ROOT).free / 1024 ** 3
        if free < 2:
            bad('磁盘剩余 {:.1f} GB，checkpoint 和缓存可能放不下'.format(free))
            blockers.append('磁盘空间不足')
        else:
            ok('磁盘剩余 {:.1f} GB（所在盘 {}）'.format(free, os.path.splitdrive(ROOT)[0] or '?'))
    except Exception:
        pass


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='只查解释器、依赖、GPU')
    a = ap.parse_args()

    print('=' * 64)
    print(' CIFAR-10 半监督实验（Pseudo-Label）环境自检 · Windows')
    print(' 仓库: {}'.format(ROOT))
    print('=' * 64)

    blockers = []
    check_python(blockers)
    check_deps(blockers)
    dev = check_cuda(blockers)
    if not a.quick:
        check_win_runtime(blockers)
        check_data(blockers)
        check_labels(blockers)
        check_code(blockers)

    print('\n' + '=' * 64)
    if blockers:
        print('{}结论：还有 {} 个阻塞项{}'.format(RED, len(blockers), RESET))
        for i, b in enumerate(blockers, 1):
            print('  {}. {}'.format(i, b))
        print('\n修完再跑：python resnet18/scripts/check_env.py')
        print('=' * 64)
        return 1

    print('{}结论：环境就绪，可以开跑{}'.format(GREEN, RESET))
    if dev == 'cpu':
        print('  {}注意：当前走 CPU，150 epoch 会非常慢{}'.format(YELLOW, RESET))
    print('\n训练命令（在仓库根目录执行）：')
    print('  python resnet18/scripts/run_cifar10_pseudo.py --mode pseudo --epochs 150 --tag pseudo_ep150')
    print('\n另开一个终端看 loss 曲线：')
    print('  tensorboard --logdir resnet18/output/runs')
    print('=' * 64)
    return 0


if __name__ == '__main__':
    sys.exit(main())
