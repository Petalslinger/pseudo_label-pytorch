#!coding:utf-8
"""训练/评估日志：stdout 与 stderr 同时写控制台和文件。

为什么要自己写而不是 `python x.py > log.txt`：
  1. 重定向后控制台看不到进度，跑 90 分钟不知道到哪了；
  2. `| tee` 在 Windows PowerShell / AutoDL 的 tmux 里行为不一致，管道缓冲还会在
     进程被 kill 时丢掉最后一段；
  3. 这里用行缓冲（buffering=1）的文件句柄，每打印一行立即落盘，
     Ctrl+C、kill、断连都能保住已有日志。

用法：
    from logutil import setup_log, log_header
    path = setup_log(tag='pseudo_ep150', prefix='train')
    log_header()
    print('日志文件:', path)
"""
import atexit
import datetime
import os
import platform
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOGDIR = os.path.join(_ROOT, 'resnet18', 'output', 'logs')

_state = {'path': None, 'file': None}


class _Tee(object):
    """把 write/flush 复制到多个流；任一流出错不影响其它流。"""

    def __init__(self, streams):
        self.streams = streams

    def write(self, data):
        n = 0
        for st in self.streams:
            try:
                n = st.write(data)
            except Exception:
                pass
        return n if n else len(data)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass

    def isatty(self):
        try:
            return self.streams[0].isatty()
        except Exception:
            return False

    @property
    def encoding(self):
        return 'utf-8'

    def reconfigure(self, **kw):
        pass


def setup_log(tag=None, prefix='run', logdir=None):
    """开始记录日志，返回日志文件路径。重复调用会先恢复原始流。"""
    close_log()
    logdir = logdir or LOGDIR
    os.makedirs(logdir, exist_ok=True)
    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    name = '{}_{}_{}.log'.format(prefix, tag or 'run', ts)
    path = os.path.join(logdir, name)

    out = sys.__stdout__ if sys.__stdout__ is not None else sys.stdout
    err = sys.__stderr__ if sys.__stderr__ is not None else sys.stderr
    for st in (out, err):
        try:
            st.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

    f = open(path, 'w', encoding='utf-8', buffering=1, newline='\n')
    _state['path'] = path
    _state['file'] = f
    sys.stdout = _Tee([out, f])
    sys.stderr = _Tee([err, f])
    return path


def close_log():
    """恢复原始 stdout/stderr 并关闭文件。"""
    f = _state.get('file')
    if f is None:
        return
    try:
        sys.stdout = sys.__stdout__ if sys.__stdout__ is not None else sys.stdout
        sys.stderr = sys.__stderr__ if sys.__stderr__ is not None else sys.stderr
    except Exception:
        pass
    try:
        f.flush()
        f.close()
    except Exception:
        pass
    _state['file'] = None


def log_path():
    return _state.get('path')


def log_header(extra=None):
    """写运行环境抬头：时间、主机、Python、torch、CUDA、GPU、命令行。"""
    sep = '=' * 72
    print(sep)
    print('运行时间 :', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    print('主机     :', platform.node())
    print('平台     :', platform.platform())
    print('Python   :', sys.version.split()[0], '@', sys.executable)
    print('工作目录 :', os.getcwd())
    print('命令行   :', ' '.join(sys.argv))
    try:
        import torch
        print('torch    :', torch.__version__)
        print('CUDA     :', torch.version.cuda,
              '(available: {})'.format(torch.cuda.is_available()))
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            cap = torch.cuda.get_device_capability(0)
            print('GPU      : {}  sm_{}{}  {:.0f} MiB'.format(
                torch.cuda.get_device_name(0), cap[0], cap[1],
                p.total_memory / 2 ** 20))
    except Exception as e:
        print('torch    : 不可用 ({})'.format(e))
    for k, v in (extra or {}).items():
        print('{:<9}: {}'.format(k, v))
    print(sep)


atexit.register(close_log)
