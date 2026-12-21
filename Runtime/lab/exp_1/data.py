"""GPU-side input pipeline. Agent-editable. The data splits are defined in train.py, not here."""
import torch
import torch.nn.functional as F

import config


def _normalize(x):
    """x in [0,1] -> normalized per-channel."""
    mean = torch.tensor(config.NORM_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(config.NORM_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def to_input(x):
    """uint8 [B,3,H,W] -> normalized float. Used for evaluation; augment() must end in the same space."""
    return _normalize(x.float().div_(255))


def _factor(B, strength, gen, device):
    return 1 + (torch.rand(B, 1, 1, 1, device=device, generator=gen) * 2 - 1) * strength


def _gray(x):
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)


def augment(x, gen):
    """Training augmentation on a uint8 GPU batch: flip, random crop (4 px zero padding), color jitter."""
    B, C, H, W = x.shape
    dev = x.device
    x = x.float().div_(255)  # work in [0,1]

    flip = torch.rand(B, device=dev, generator=gen) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)

    pad = 4
    xp = F.pad(x, (pad, pad, pad, pad))
    i = torch.randint(0, 2 * pad + 1, (B,), device=dev, generator=gen)
    j = torch.randint(0, 2 * pad + 1, (B,), device=dev, generator=gen)
    rows = (i[:, None] + torch.arange(H, device=dev))[:, None, :, None]
    cols = (j[:, None] + torch.arange(W, device=dev))[:, None, None, :]
    b = torch.arange(B, device=dev)[:, None, None, None]
    c = torch.arange(C, device=dev)[None, :, None, None]
    x = xp[b, c, rows, cols]

    s = config.JITTER
    if s > 0:
        x = (x * _factor(B, s, gen, dev)).clamp_(0, 1)                    # brightness
        m = _gray(x).mean((2, 3), keepdim=True)
        x = ((x - m) * _factor(B, s, gen, dev) + m).clamp_(0, 1)         # contrast
        g = _gray(x)
        x = ((x - g) * _factor(B, s, gen, dev) + g).clamp_(0, 1)         # saturation
    return _normalize(x)
