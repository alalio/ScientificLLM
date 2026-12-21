"""Optimizer, LR schedule, mixup and loss. Agent-editable.

On a branch (probe), train.py rebuilds the optimizer and schedule from config and keeps only
the AdamW moments, so changes to LR, WD, betas or schedule shape take effect at the branch point.
"""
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
        betas=(0.9, 0.95),   # exp_10: faster 2nd-moment adaptation for the short 2320-step run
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
