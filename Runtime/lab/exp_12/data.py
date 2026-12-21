"""GPU-side input pipeline. Agent-editable. The data splits are defined in train.py, not here."""
import torch
import torch.nn.functional as F

import config


def to_input(x):
    """uint8 [B,3,H,W] -> float in [0,1]. Used for evaluation; augment() must end in the same space."""
    return x.float().div_(255)


def _factor(B, strength, gen, device):
    return 1 + (torch.rand(B, 1, 1, 1, device=device, generator=gen) * 2 - 1) * strength


def _gray(x):
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)


def _erase(x, gen, prob=0.5, lo=8, hi=14):
    """Random erasing (CutOut): zero one random [lo,hi]px rectangle per image with prob `prob`.

    Occlusion augmentation: removes a region (cutmix instead replaces one with another image),
    forcing the model to not rely on any single part of the image. Vectorised over the batch.
    """
    B, C, H, W = x.shape
    dev = x.device
    do = torch.rand(B, device=dev, generator=gen) < prob                       # which images
    if not bool(do.any()):
        return x
    span = hi - lo + 1
    h = lo + (torch.rand(B, device=dev, generator=gen) * span).long()          # [lo, hi]
    w = lo + (torch.rand(B, device=dev, generator=gen) * span).long()
    y0 = (torch.rand(B, device=dev, generator=gen) * (H - h + 1).float()).long()
    x0 = (torch.rand(B, device=dev, generator=gen) * (W - w + 1).float()).long()
    yy = torch.arange(H, device=dev)
    xx = torch.arange(W, device=dev)
    in_y = (yy[None, :] >= y0[:, None]) & (yy[None, :] < (y0 + h)[:, None])    # [B, H]
    in_x = (xx[None, :] >= x0[:, None]) & (xx[None, :] < (x0 + w)[:, None])    # [B, W]
    mask = (in_y[:, :, None] & in_x[:, None, :]) & do[:, None, None]           # [B, H, W]
    return x.masked_fill(mask[:, None], 0.0)


def augment(x, gen):
    """Training augmentation on a uint8 GPU batch: flip, random crop (4 px zero padding), color jitter, random erasing."""
    B, C, H, W = x.shape
    dev = x.device
    x = to_input(x)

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
    x = _erase(x, gen)                                                    # random erasing (CutOut)
    return x
