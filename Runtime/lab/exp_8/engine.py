"""Optimizer, LR schedule, mixup and loss. Agent-editable.

On a branch (probe), train.py rebuilds the optimizer and schedule from config and keeps only
the AdamW moments, so changes to LR, WD, betas or schedule shape take effect at the branch point.
"""
import torch
import torch.nn.functional as F
from timm.data.mixup import Mixup
from torch import nn, optim

import config


class TransientScaledOneCycleLR(optim.lr_scheduler.OneCycleLR):
    """Apply 0.8 LR scaling only during epochs 21-23, then restore the master LR."""

    def __init__(self, optimizer, steps_per_epoch, late_epoch=20, window_epochs=3,
                 late_scale=0.8, **kwargs):
        self.late_step = late_epoch * steps_per_epoch
        self.late_end_step = (late_epoch + window_epochs) * steps_per_epoch
        self.late_scale = late_scale
        super().__init__(optimizer, steps_per_epoch=steps_per_epoch, **kwargs)

    def step(self, epoch=None):
        super().step(epoch)
        if self.late_step < self.last_epoch <= self.late_end_step:
            for group in self.optimizer.param_groups:
                group["lr"] *= self.late_scale
            self._last_lr = [group["lr"] for group in self.optimizer.param_groups]


def build_optimizer(model: nn.Module, steps_per_epoch: int):
    """AdamW with two groups (decay / no decay) and the transient-scaled OneCycleLR."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        is_bias = name.endswith(".bias") or "relative_position_bias_table" in name
        is_norm_weight = p.ndim == 1 and not is_bias
        if is_bias or (is_norm_weight and not config.DECAY_NORM_WEIGHTS):
            no_decay.append(p)
        else:
            decay.append(p)
    optimizer = optim.AdamW(
        [{"params": decay, "weight_decay": config.WEIGHT_DECAY},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=config.BASE_LEARNING_RATE,
    )
    scheduler = TransientScaledOneCycleLR(
        optimizer,
        steps_per_epoch=steps_per_epoch,
        max_lr=config.BASE_LEARNING_RATE,
        epochs=config.EPOCHS,
        pct_start=config.PCT_START,
        div_factor=config.DIV_FACTOR,
        final_div_factor=config.FINAL_DIV_FACTOR,
    )
    return optimizer, scheduler


def build_mixup():
    return Mixup(
        mixup_alpha=config.MIXUP_ALPHA,
        cutmix_alpha=config.CUTMIX_ALPHA,
        prob=config.MIXUP_PROB,
        switch_prob=config.MIXUP_SWITCH_PROB,
        mode="batch",
        label_smoothing=config.LABEL_SMOOTHING,
        num_classes=config.NUM_CLASSES,
    )


def loss_fn(logits, soft_targets):
    """Cross-entropy against mixed, smoothed targets."""
    return torch.sum(-F.log_softmax(logits.float(), dim=1) * soft_targets, dim=1).mean()
