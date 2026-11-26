#!coding:utf-8
import torch
from torch.nn import functional as F

from pathlib import Path
from util.datasets import NO_LABEL


class PseudoLabel:
    """Pseudo-Label（Lee, 2013）训练器。

    损失 = 有标签样本的交叉熵 + alpha(t) * 无标签样本对伪标签的交叉熵
    alpha(t) = 0                      , t <= T1
             = (t-T1)/(T2-T1) * af    , T1 < t < T2
             = af                     , t >= T2
    其中 t 为 epoch 序号。
    """

    def __init__(self, model, optimizer, loss_fn, device, config, writer=None,
                 save_dir=None, save_freq=5):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.save_dir = save_dir
        self.save_freq = save_freq
        self.device = device
        self.writer = writer
        self.labeled_bs = config.labeled_batch_size
        self.global_step = 0
        self.test_step = 0
        self.epoch = 0
        self._best = 0.0
        self.T1, self.T2 = config.t1, config.t2
        self.af = config.af

        self.use_amp = bool(getattr(config, 'amp', False)) and str(device).startswith('cuda')
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None
        # 与 model.to(memory_format=channels_last) 配套：输入张量也要是 NHWC，
        # 否则每层都会隐式重排，反而更慢。
        self.channels_last = bool(getattr(config, 'channels_last', False)) \
            and str(device).startswith('cuda')

    def unlabeled_weight(self):
        """Pseudo-Label 论文的权重斜坡。"""
        alpha = 0.0
        if self.epoch > self.T1:
            alpha = (self.epoch - self.T1) / (self.T2 - self.T1) * self.af
            if self.epoch > self.T2:
                alpha = self.af
        return alpha

    def _iteration(self, data_loader, print_freq, is_train=True):
        """跑一个 epoch，返回各项指标均值。"""
        loop_loss, loop_labeled, loop_unlabeled, loop_acc = [], [], [], []
        labeled_n = 0
        mode = "train" if is_train else "test"
        alpha = self.unlabeled_weight()
        nb = len(data_loader)

        for batch_idx, (data, targets) in enumerate(data_loader):
            data = data.to(self.device, non_blocking=True)
            if self.channels_last:
                data = data.to(memory_format=torch.channels_last)
            targets = targets.to(self.device, non_blocking=True)

            if is_train:
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    outputs = self.model(data)
                    labeled_bs = self.labeled_bs
                    labeled_loss = torch.sum(self.loss_fn(outputs, targets)) / labeled_bs
                    with torch.no_grad():
                        pseudo_labeled = outputs.max(1)[1]
                    unlabeled_loss = torch.sum(
                        targets.eq(NO_LABEL).float() * self.loss_fn(outputs, pseudo_labeled)) \
                        / (data.size(0) - labeled_bs + 1e-10)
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

            loop_loss.append(loss.item())
            loop_labeled.append(labeled_loss.item())
            loop_unlabeled.append(unlabeled_loss.item())

            # 训练 batch 里混有 NO_LABEL 样本，准确率只统计有真实标签的那部分
            pred = outputs.max(1)[1]
            mask = targets.ne(NO_LABEL)
            correct = int((pred.eq(targets) & mask).sum().item())
            n_gt = int(mask.sum().item())
            labeled_n += n_gt
            loop_acc.append((correct, n_gt))

            if print_freq > 0 and (batch_idx % print_freq) == 0:
                print("[{}]loss[{:<3}]\t labeled loss: {:.3f}\t unlabeled loss: {:.3f}\t "
                      "loss: {:.3f}\t Acc: {:.3%}".format(
                          mode, batch_idx, labeled_loss.item(), unlabeled_loss.item(),
                          loss.item(), correct / max(n_gt, 1)))
                if self.writer:
                    self.writer.add_scalar(mode + '_global_loss', loss.item(), step)
                    self.writer.add_scalar(mode + '_global_accuracy', correct / max(n_gt, 1), step)

        mean_loss = sum(loop_loss) / nb
        mean_labeled = sum(loop_labeled) / nb
        mean_unlabeled = sum(loop_unlabeled) / nb
        mean_acc = sum(c for c, _ in loop_acc) / max(labeled_n, 1)
        print(">>>[{}]loss\t loss: {:.3f}\t labeled: {:.3f}\t unlabeled: {:.3f}\t Acc: {:.3%}".format(
            mode, mean_loss, mean_labeled, mean_unlabeled, mean_acc))

        if self.writer:
            self.writer.add_scalar(mode + '_epoch_loss', mean_loss, self.epoch)
            self.writer.add_scalar(mode + '_epoch_accuracy', mean_acc, self.epoch)
            if is_train:
                self.writer.add_scalar('train_labeled_loss', mean_labeled, self.epoch)
                self.writer.add_scalar('train_unlabeled_loss', mean_unlabeled, self.epoch)
                self.writer.add_scalar('unlabeled_weight', alpha, self.epoch)
            self.writer.flush()

        return {'loss': mean_loss, 'labeled_loss': mean_labeled,
                'unlabeled_loss': mean_unlabeled, 'acc': mean_acc}

    def train(self, data_loader, print_freq=20):
        self.model.train()
        with torch.enable_grad():
            return self._iteration(data_loader, print_freq, is_train=True)

    def test(self, data_loader, print_freq=10):
        self.model.eval()
        with torch.no_grad():
            return self._iteration(data_loader, print_freq, is_train=False)

    def loop(self, epochs, train_data, test_data, scheduler=None, print_freq=-1,
             start_epoch=0, eval_freq=1):
        best = getattr(self, '_best', 0.0)
        last_acc = 0.0
        for ep in range(start_epoch, epochs):
            self.epoch = ep
            print("------ Training epochs: {} ------".format(ep))
            self.train(train_data, print_freq)
            # 测试集 10000 张 = 79 个 batch，约占一个 epoch 的 11% 时间。
            # 曲线不需要每个点，隔几个 epoch 测一次能省下这部分。
            if eval_freq <= 1 or ep % eval_freq == 0 or ep == epochs - 1:
                print("------ Testing epochs: {} ------".format(ep))
                res = self.test(test_data, print_freq)
                last_acc = res['acc']
            else:
                res = {'acc': last_acc}
            if scheduler is not None:
                scheduler.step()
            if res['acc'] > best:
                best = res['acc']
                self._best = best
                self.save(ep, name='best')
            if self.save_freq and ep % self.save_freq == 0:
                self.save(ep)
        print('best test acc: {:.3%}'.format(best))
        return best

    def save(self, epoch, name=None):
        if self.save_dir is None:
            return
        model_out_path = Path(self.save_dir)
        model_out_path.mkdir(parents=True, exist_ok=True)
        net = self.model.module if hasattr(self.model, 'module') else self.model
        state = {"epoch": epoch, "weight": net.state_dict(), "arch": None,
                 # 续训要恢复优化器动量，否则前几个 epoch 会抖
                 "optimizer": self.optimizer.state_dict(),
                 "best": getattr(self, '_best', 0.0)}
        if self.scaler is not None:
            state["scaler"] = self.scaler.state_dict()
        fn = "model_{}.pth".format(name) if name else "model_epoch_{}.pth".format(epoch)
        torch.save(state, model_out_path / fn)

    def load(self, path):
        """从 checkpoint 续训，返回已完成的 epoch 数（从该 epoch+1 继续）。"""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        net = self.model.module if hasattr(self.model, 'module') else self.model
        state = {k.replace('module.', ''): v for k, v in ckpt['weight'].items()}
        net.load_state_dict(state)
        if 'optimizer' in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt['optimizer'])
            except Exception as e:
                print('[warn] 优化器状态无法恢复（结构或 lr 变了），只恢复权重:', e)
        if self.scaler is not None and 'scaler' in ckpt:
            self.scaler.load_state_dict(ckpt['scaler'])
        self._best = float(ckpt.get('best', 0.0))
        ep = int(ckpt.get('epoch', 0))
        print('resume: 已恢复到 epoch {}，best test acc {:.3%}'.format(ep, self._best))
        return ep
