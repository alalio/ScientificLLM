"""Optimizer, LR schedule, mixup and loss. Agent-editable.

On a branch (probe), train.py rebuilds the optimizer and schedule from config and keeps only
the AdamW moments, so changes to LR, WD, betas or schedule shape take effect at the branch point.
"""
import os
import re

import torch
import torch.nn.functional as F
from timm.data.mixup import Mixup
from torch import nn, optim

import config


def build_optimizer(model: nn.Module, steps_per_epoch: int):
    """AdamW with two groups (decay / no decay) and OneCycleLR stepped once per iteration."""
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
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.BASE_LEARNING_RATE,
        steps_per_epoch=steps_per_epoch,
        epochs=config.EPOCHS,
        pct_start=config.PCT_START,
        div_factor=config.DIV_FACTOR,
        final_div_factor=config.FINAL_DIV_FACTOR,
    )
    return optimizer, scheduler


class MixupAlphaDecay:
    """Linearly decay mixup/cutmix alphas from their config values at
    MIXUP_ALPHA_DECAY_START to FLOOR x config values at MIXUP_ALPHA_DECAY_END
    (absolute epochs; branch probes seed the counter from HARNESS_RESUME's
    ckpt_ep<N>.pt). Partial softening: some margin sharpening, less
    memorisation than switching mixup off entirely."""

    def __init__(self, mixup):
        self._mixup = mixup
        steps_per_epoch = -(-config.TRAIN_IMAGES_PER_CLASS * config.NUM_CLASSES
                           // config.BATCH_SIZE)  # ceil
        self._spe = steps_per_epoch
        self._start = int(getattr(config, "MIXUP_ALPHA_DECAY_START", 20))
        self._end = int(getattr(config, "MIXUP_ALPHA_DECAY_END", 40))
        self._floor = float(getattr(config, "MIXUP_ALPHA_DECAY_FLOOR", 0.25))
        self._calls = 0
        m = re.search(r"ckpt_ep(\d+)\.pt$", os.environ.get("HARNESS_RESUME") or "")
        if m:
            self._calls = int(m.group(1)) * steps_per_epoch

    def __call__(self, x, y):
        epoch = self._calls // self._spe + 1
        self._calls += 1
        if epoch <= self._start:
            mult = 1.0
        elif epoch >= self._end:
            mult = self._floor
        else:
            mult = 1.0 - (1.0 - self._floor) * (epoch - self._start) / (self._end - self._start)
        self._mixup.mixup_alpha = config.MIXUP_ALPHA * mult
        self._mixup.cutmix_alpha = config.CUTMIX_ALPHA * mult
        return self._mixup(x, y)


def build_mixup():
    return MixupAlphaDecay(
        Mixup(
            mixup_alpha=config.MIXUP_ALPHA,
            cutmix_alpha=config.CUTMIX_ALPHA,
            prob=config.MIXUP_PROB,
            switch_prob=config.MIXUP_SWITCH_PROB,
            mode="batch",
            label_smoothing=config.LABEL_SMOOTHING,
            num_classes=config.NUM_CLASSES,
        )
    )


def loss_fn(logits, soft_targets):
    """Cross-entropy against mixed, smoothed targets."""
    return torch.sum(-F.log_softmax(logits.float(), dim=1) * soft_targets, dim=1).mean()
