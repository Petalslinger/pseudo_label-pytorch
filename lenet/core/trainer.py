#!coding:utf-8
"""Pseudo-Label（Lee, 2013）训练器。

损失：

    L = (1/N_L) Σ_{i∈L} CE(f(x_i), y_i)
      + α(t) · (1/N_U) Σ_{j∈U} CE(f(x_j), argmax_k f_k(x_j))

权重斜坡（论文式 (5)，t 为 epoch 序号）：

    α(t) = 0                                , t <= T1
         = (t - T1) / (T2 - T1) · α_f       , T1 < t < T2
         = α_f                              , t >= T2

默认 T1=30, T2=100, α_f=0.3：前 30 epoch 纯监督热身，让模型先有基本判别力，
之后 70 epoch 线性升到 0.3，避免早期伪标签噪声污染。

本文件只依赖 torch，不依赖项目里任何别的模块，方便单独抄去改。
"""
import os
from pathlib import Path

import torch

NO_LABEL = -1


class PseudoLabelTrainer(object):
    """一个 epoch 的训练/测试循环 + 权重斜坡 + checkpoint 存取。"""

    def __init__(self, model, optimizer, loss_fn, device, labeled_batch_size,
                 t1=30, t2=100, af=0.3, writer=None, save_dir=None, save_freq=0,
                 amp=False):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.labeled_bs = labeled_batch_size
        self.T1, self.T2, self.af = float(t1), float(t2), float(af)
        self.writer = writer
        self.save_dir = save_dir
        self.save_freq = save_freq

        self.epoch = 0
        self.global_step = 0
        self.test_step = 0
        self.best = 0.0

        # AMP：只有 CUDA 上才有意义；CPU 上 GradScaler 会直接报错
        self.use_amp = bool(amp) and str(device).startswith('cuda')
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None

    # -------------------------------------------------------------- 权重斜坡
    def unlabeled_weight(self, epoch=None):
        e = self.epoch if epoch is None else epoch
        if e <= self.T1:
            return 0.0
        if e >= self.T2:
            return self.af
        return (e - self.T1) / (self.T2 - self.T1) * self.af

    # -------------------------------------------------------------- 单 epoch
    def _iteration(self, data_loader, print_freq=0, is_train=True):
        """跑一个 epoch，返回 {'loss','labeled_loss','unlabeled_loss','acc'} 的均值。"""
        loop_loss, loop_labeled, loop_unlabeled = [], [], []
        correct_n, gt_n = 0, 0
        mode = 'train' if is_train else 'test'
        alpha = self.unlabeled_weight()
        nb = max(len(data_loader), 1)

        self.model.train(is_train)
        for batch_idx, (data, targets) in enumerate(data_loader):
            data = data.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            if is_train:
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    outputs = self.model(data)
                    # 有标签部分：整批算 CE，再按 labeled_bs 归一化（NO_LABEL 被 ignore）
                    labeled_loss = torch.sum(self.loss_fn(outputs, targets)) / self.labeled_bs
                    with torch.no_grad():
                        pseudo_labeled = outputs.max(1)[1]
                    # 无标签部分：对伪标签算 CE，按无标签样本数归一化
                    n_unlab = data.size(0) - self.labeled_bs
                    unlabeled_loss = torch.sum(
                        targets.eq(NO_LABEL).float() * self.loss_fn(outputs, pseudo_labeled)
                    ) / max(n_unlab, 1)
                    loss = labeled_loss + alpha * unlabeled_loss

                self.optimizer.zero_grad(set_to_none=True)
                if self.use_amp:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    self.optimizer.step()
                self.global_step += 1
                step = self.global_step
            else:
                with torch.no_grad(), torch.amp.autocast('cuda', enabled=self.use_amp):
                    outputs = self.model(data)
                    labeled_loss = torch.zeros((), device=self.device)
                    unlabeled_loss = torch.zeros((), device=self.device)
                    loss = torch.mean(self.loss_fn(outputs, targets))
                self.test_step += 1
                step = self.test_step

            loop_loss.append(float(loss.item()))
            loop_labeled.append(float(labeled_loss.item()))
            loop_unlabeled.append(float(unlabeled_loss.item()))

            # 训练 batch 混有 NO_LABEL 样本，准确率只统计有真实标签的那部分
            pred = outputs.max(1)[1]
            mask = targets.ne(NO_LABEL)
            correct_n += int((pred.eq(targets) & mask).sum().item())
            gt_n += int(mask.sum().item())

            if print_freq > 0 and batch_idx % print_freq == 0:
                print('[{}] loss[{:<4}]  labeled {:.3f}  unlabeled {:.3f}  '
                      'total {:.3f}  acc {:.2%}'.format(
                          mode, batch_idx, loop_labeled[-1], loop_unlabeled[-1],
                          loop_loss[-1], correct_n / max(gt_n, 1)))
                if self.writer:
                    self.writer.add_scalar(mode + '_global_loss', loop_loss[-1], step)
                    self.writer.add_scalar(mode + '_global_accuracy',
                                           correct_n / max(gt_n, 1), step)

        res = {
            'loss': sum(loop_loss) / nb,
            'labeled_loss': sum(loop_labeled) / nb,
            'unlabeled_loss': sum(loop_unlabeled) / nb,
            'acc': correct_n / max(gt_n, 1),
        }
        print('>>>[{}] loss {:.3f}  labeled {:.3f}  unlabeled {:.3f}  acc {:.2%}'.format(
            mode, res['loss'], res['labeled_loss'], res['unlabeled_loss'], res['acc']))

        if self.writer:
            self.writer.add_scalar(mode + '_epoch_loss', res['loss'], self.epoch)
            self.writer.add_scalar(mode + '_epoch_accuracy', res['acc'], self.epoch)
            if is_train:
                self.writer.add_scalar('train_labeled_loss', res['labeled_loss'], self.epoch)
                self.writer.add_scalar('train_unlabeled_loss', res['unlabeled_loss'], self.epoch)
                self.writer.add_scalar('unlabeled_weight', alpha, self.epoch)
            self.writer.flush()
        return res

    def train(self, data_loader, print_freq=0):
        with torch.enable_grad():
            return self._iteration(data_loader, print_freq, is_train=True)

    def test(self, data_loader, print_freq=0):
        with torch.no_grad():
            return self._iteration(data_loader, print_freq, is_train=False)

    # -------------------------------------------------------------- 主循环
    def loop(self, epochs, train_loader, test_loader, scheduler=None,
             print_freq=0, start_epoch=0, eval_freq=1):
        last_acc = 0.0
        for ep in range(start_epoch, epochs):
            self.epoch = ep
            print('------ epoch {}/{}  alpha={:.3f} ------'.format(
                ep + 1, epochs, self.unlabeled_weight()))
            self.train(train_loader, print_freq)

            # 测试集 10000 张约占一个 epoch 的 11% 时间，曲线不需要每个点
            if eval_freq <= 1 or ep % eval_freq == 0 or ep == epochs - 1:
                res = self.test(test_loader, print_freq)
                last_acc = res['acc']
            else:
                res = {'acc': last_acc}

            if scheduler is not None:
                scheduler.step()

            if res['acc'] > self.best:
                self.best = res['acc']
                self.save(ep, name='best')
            if self.save_freq and ep % self.save_freq == 0:
                self.save(ep)
        print('best test acc: {:.3%}'.format(self.best))
        return self.best

    # -------------------------------------------------------------- 存取
    def _net(self):
        return self.model.module if hasattr(self.model, 'module') else self.model

    def save(self, epoch, name=None):
        if not self.save_dir:
            return
        out = Path(self.save_dir)
        out.mkdir(parents=True, exist_ok=True)
        state = {'epoch': epoch, 'weight': self._net().state_dict(),
                 'optimizer': self.optimizer.state_dict(), 'best': self.best}
        if self.scaler is not None:
            state['scaler'] = self.scaler.state_dict()
        fn = 'model_{}.pth'.format(name) if name else 'model_epoch_{}.pth'.format(epoch)
        torch.save(state, out / fn)

    def load(self, path):
        """从 checkpoint 续训，返回已完成的 epoch 序号。"""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        state = {k.replace('module.', ''): v for k, v in ckpt['weight'].items()}
        self._net().load_state_dict(state)
        if 'optimizer' in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt['optimizer'])
            except Exception as e:
                print('[warn] 优化器状态无法恢复，只恢复权重:', e)
        if self.scaler is not None and 'scaler' in ckpt:
            self.scaler.load_state_dict(ckpt['scaler'])
        self.best = float(ckpt.get('best', 0.0))
        ep = int(ckpt.get('epoch', 0))
        print('resume: 已恢复到 epoch {}，best test acc {:.3%}'.format(ep, self.best))
        return ep


def find_resume_ckpt(path):
    """--resume 传目录时取里面 epoch 最大的 model_epoch_*.pth；传文件则原样返回。"""
    if not path:
        return ''
    if not os.path.isdir(path):
        return path
    cands = [f for f in os.listdir(path)
             if f.startswith('model_epoch_') and f.endswith('.pth')]
    if not cands:
        print('[warn] 目录里没有 model_epoch_*.pth，从头训练:', path)
        return ''
    return os.path.join(path, max(cands, key=lambda f: int(f[len('model_epoch_'):-4])))
