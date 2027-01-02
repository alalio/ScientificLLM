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


class MixupCurriculum:
    """Mixup/CutMix for the first MIXUP_CLEAN_AFTER_EPOCHS epochs, then clean
    (one-hot, label-smoothed) targets only. Soft mixed targets blunt the margin
    between within-superclass classes; the clean phase sharpens rank-1 decisions.
    Counts calls per process: every rank iterates steps_per_epoch times per
    epoch, so all ranks switch at the same epoch boundary. A branch probe
    starts the counter at 0, so --set MIXUP_CLEAN_AFTER_EPOCHS=0 makes the
    whole probe clean (the branch-phase contrast vs the mixup control)."""

    def __init__(self, mixup, clean_after_epochs):
        self._mixup = mixup
        steps_per_epoch = -(-config.TRAIN_IMAGES_PER_CLASS * config.NUM_CLASSES
                           // config.BATCH_SIZE)  # ceil
        self._clean_after = int(clean_after_epochs) * steps_per_epoch
        # Branch probes resume from ckpt_ep<N>.pt (HARNESS_RESUME); seed the
        # counter at the branch epoch so clean_after is an absolute epoch.
        self._calls = 0
        m = re.search(r"ckpt_ep(\d+)\.pt$", os.environ.get("HARNESS_RESUME") or "")
        if m:
            self._calls = int(m.group(1)) * steps_per_epoch

    def __call__(self, x, y):
        self._calls += 1
        if self._calls <= self._clean_after:
            return self._mixup(x, y)
        t = F.one_hot(y, num_classes=config.NUM_CLASSES).float()
        t = t * (1 - config.LABEL_SMOOTHING) + config.LABEL_SMOOTHING / config.NUM_CLASSES
        return x, t


def build_mixup():
    return MixupCurriculum(
        Mixup(
            mixup_alpha=config.MIXUP_ALPHA,
            cutmix_alpha=config.CUTMIX_ALPHA,
            prob=config.MIXUP_PROB,
            switch_prob=config.MIXUP_SWITCH_PROB,
            mode="batch",
            label_smoothing=config.LABEL_SMOOTHING,
            num_classes=config.NUM_CLASSES,
        ),
        getattr(config, "MIXUP_CLEAN_AFTER_EPOCHS", 20),
    )


def loss_fn(logits, soft_targets):
    """Cross-entropy against mixed, smoothed targets."""
    return torch.sum(-F.log_softmax(logits.float(), dim=1) * soft_targets, dim=1).mean()
