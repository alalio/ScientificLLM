"""Harness-owned training loop. The harness restores this file before every run, so edits here
are lost: change config.py, model.py, engine.py or data.py instead.

Runs on one GPU (python train.py) or on several with DDP (torchrun --nproc_per_node=N train.py).
With DDP each GPU takes BATCH_SIZE / N images of every global batch and every evaluation is
split across the GPUs; rank 0 alone writes the outputs.

Environment (all optional):
  HARNESS_OUT=dir            where outputs go (default: current folder)
  HARNESS_RESUME=path        branch from a checkpoint: weights, AdamW moments, AMP scale. The
                             optimizer and schedule are rebuilt from config, so LR/WD/schedule
                             changes take effect at the branch point.
  HARNESS_STOP_EPOCH=n       stop after epoch n; the LR schedule still spans config.EPOCHS
  HARNESS_SEED=s             batch order, augmentation, mixup and drop-path are re-seeded every
                             epoch from (s, epoch): two runs with the same seed see the same batches
  HARNESS_SET=json           config overrides for this run, e.g. '{"LABEL_SMOOTHING": 0.05}'
  HARNESS_BRANCH_EPOCHS=a,b  epochs at which runs starting from scratch save checkpoints
  HARNESS_SYNC_BN=1          synchronise BatchNorm across GPUs (default: per-GPU BatchNorm)

Outputs: metrics.json (rewritten every epoch), dynamics.jsonl (one line per epoch), state.pt,
per_class_val_acc.json, ckpt_ep{10,20,30}.pt.

Harness-owned mechanism hooks (set by `lab probe` / `lab confirm --hook`, never
edited by the agent; recorded in metrics.json['harness_hooks']):
  HARNESS_EMA_DECAY=0.995   EMA of weights, evaluated alongside the raw model
  HARNESS_SWA_START=30      stochastic weight average from this epoch onward
  HARNESS_TTA=1             original + horizontal-flip TTA at final evaluation
  HARNESS_LOGIT_ADJUST=auto in-sample temperature/class-bias fit on val (diagnostic)
"""
import random, numpy as np, torch
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

import config

FROZEN = ("DATA_DIR", "IMAGE_SIZE", "NUM_CLASSES", "TRAIN_IMAGES_PER_CLASS",
          "VAL_IMAGES_PER_CLASS", "BATCH_SIZE", "EPOCHS")
BRANCH_EPOCHS = tuple(int(e) for e in os.environ.get("HARNESS_BRANCH_EPOCHS", "10,20,30").split(","))
STAT_EVERY = 4            # iterations between gradient-norm samples
CLEAN_TRAIN_STRIDE = 6    # every 6th training image (5,000) is evaluated without augmentation
KINDS = {"l1": "mbconv", "l2": "win_attn", "l3": "grid_attn"}
SYNC_BN = os.environ.get("HARNESS_SYNC_BN", "0") == "1"

warnings.filterwarnings("ignore", message=".*lr_scheduler.step.*")


def apply_overrides(overrides=None):
    if overrides is None:
        overrides = json.loads(os.environ.get("HARNESS_SET") or "{}")
    if "EPOCHS" in overrides and os.environ.get("HARNESS_UNFREEZE_EPOCHS") != "1":
        sys.exit("EPOCHS is frozen; operator must set HARNESS_UNFREEZE=EPOCHS")
    for k, v in overrides.items():
        if k in FROZEN and not (k == "EPOCHS" and os.environ.get("HARNESS_UNFREEZE_EPOCHS") == "1"):
            sys.exit(f"HARNESS_SET may not change frozen key {k}")
        if not hasattr(config, k):
            sys.exit(f"HARNESS_SET: unknown config key {k}")
        setattr(config, k, v)
    return overrides


def harness_hooks():
    """Mechanism hooks active in this run (all harness-owned, env-parameterised)."""
    return {
        "ema_decay": float(os.environ.get("HARNESS_EMA_DECAY") or 0),
        "swa_start": int(os.environ.get("HARNESS_SWA_START") or 0),
        "tta": os.environ.get("HARNESS_TTA") == "1",
        "logit_adjust": os.environ.get("HARNESS_LOGIT_ADJUST") or "",
    }


def _float_snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()
            if v.is_floating_point()}


def _load_float_snapshot(model, snap):
    sd = model.state_dict()
    for k, v in snap.items():
        sd[k].copy_(v)


@torch.no_grad()
def _ema_update(avg, model, decay, step):
    sd = model.state_dict()
    d = min(decay, (1 + step) / (10 + step))
    for k, v in avg.items():
        v.mul_(d).add_(sd[k], alpha=1 - d)


@torch.no_grad()
def _swa_update(avg, model, n):
    sd = model.state_dict()
    for k, v in avg.items():
        v.mul_(n / (n + 1)).add_(sd[k], alpha=1 / (n + 1))


@torch.no_grad()
def evaluate_tta(model, x_u8, y, to_input, batch=1000, distributed=False):
    """Average probabilities over the original image and its horizontal flip."""
    model.eval()
    def probs_of(xs):
        ps = []
        for i in range(0, len(xs), batch):
            xb = to_input(xs[i:i + batch])
            with torch.autocast(xb.device.type, dtype=torch.float16, enabled=xb.is_cuda):
                ps.append(model(xb).float().softmax(1))
        return torch.cat(ps) if ps else torch.zeros(0, device=y.device)
    if distributed:
        rank, world = dist.get_rank(), dist.get_world_size()
        n = len(y)
        per = (n + world - 1) // world
        lo, hi = min(n, rank * per), min(n, (rank + 1) * per)
        p = 0.5 * (probs_of(x_u8[lo:hi]) + probs_of(torch.flip(x_u8[lo:hi], [-1])))
        part = torch.zeros(4, per, device=y.device)
        part[0, :hi - lo] = -p.gather(1, y[lo:hi, None]).squeeze(1).log()
        c, pr = p.max(1)
        part[1, :hi - lo] = c
        part[2, :hi - lo] = pr.float()
        part[3, :hi - lo] = 1
        parts = [torch.empty_like(part) for _ in range(world)]
        dist.all_gather(parts, part)
        full = torch.cat(parts, 1)[:, :n]
        loss, conf, pred = full[0], full[1], full[2].long()
        ok = (pred == y).float()
        counts = torch.bincount(y, minlength=config.NUM_CLASSES).clamp(min=1)
        pc = torch.zeros(config.NUM_CLASSES, device=y.device).index_add_(0, y, ok) / counts
        return {"loss": loss.mean().item(), "acc": ok.mean().item(), "ece": 0.0,
                "mean_conf": conf.mean().item(), "per_class": pc.tolist(), "pred": pred}
    p = 0.5 * (probs_of(x_u8) + probs_of(torch.flip(x_u8, [-1])))
    loss = -p.gather(1, y[:, None]).squeeze(1).log()
    conf, pred = p.max(1)
    return _metrics(loss, conf, pred, y, 15)


@torch.no_grad()
def fit_logit_adjust(model, d, to_input, n_images=5000):
    """In-sample temperature + class-bias fit on validation logits (diagnostic)."""
    step = max(1, len(d["val_x"]) // n_images)
    x, y = d["val_x"][::step][:n_images], d["val_y"][::step][:n_images]
    ls, ys = [], []
    for i in range(0, len(x), 1000):
        xb = to_input(x[i:i + 1000])
        with torch.autocast(xb.device.type, dtype=torch.float16, enabled=xb.is_cuda):
            ls.append(model(xb).float().cpu())
        ys.append(y[i:i + 1000].cpu())
    logits, y = torch.cat(ls), torch.cat(ys)
    def ece(z):
        p = z.softmax(1)
        c, pr = p.max(1)
        ok = (pr == y).float()
        e = 0.0
        for lo, hi in zip(torch.linspace(0, 1, 16)[:-1], torch.linspace(0, 1, 16)[1:]):
            m = (c > lo) & (c <= hi)
            if m.any():
                e += m.float().mean().item() * abs(ok[m].mean().item() - c[m].mean().item())
        return e
    best = min(((T, ece(logits / T)) for T in np.arange(0.5, 2.51, 0.05)), key=lambda t: t[1])
    bias = torch.zeros(config.NUM_CLASSES)
    for _ in range(30):
        p = (logits + bias).softmax(1)
        oh = torch.zeros_like(p).scatter_(1, y[:, None], 1.0)
        bias += 0.5 * (oh - p).sum(0) / (len(y) / config.NUM_CLASSES)
    z = logits + bias
    return {"temperature": round(float(best[0]), 3), "ece_before": round(ece(logits), 4),
            "ece_after_temperature": round(best[1], 4),
            "ece_after_bias": round(ece(z), 4),
            "bias_std": round(float(bias.std()), 4),
            "acc_after_bias": round(float((z.argmax(1) == y).float().mean()), 4),
            "in_sample_warning": "fitted on val: upper bound, not an unbiased estimate"}


def group_key(name):
    p = name.split(".")
    if p[0] == "blocks" and len(p) > 4:
        return f"s{p[1]}.{KINDS.get(p[4], p[4])}"
    return {"stem": "stem", "pre_cl": "head"}.get(p[0], p[0])


def short_name(name):
    p = name.split(".")
    if p[0] == "blocks" and len(p) > 4:
        return f"s{p[1]}.L{p[3]}.{KINDS.get(p[4], p[4])}"
    return group_key(name)


def load_data(device):
    """Frozen splits: train = images 0..299 of each class, val = 300..399, test = official 10,000."""
    from torchvision import datasets
    tr = datasets.CIFAR100(root=config.DATA_DIR, train=True, download=True)
    te = datasets.CIFAR100(root=config.DATA_DIR, train=False, download=True)
    targets = np.array(tr.targets)
    n_tr, n_va = config.TRAIN_IMAGES_PER_CLASS, config.VAL_IMAGES_PER_CLASS
    tr_idx, va_idx = [], []
    for c in range(config.NUM_CLASSES):
        idx = np.where(targets == c)[0]
        tr_idx.append(idx[:n_tr])
        va_idx.append(idx[n_tr:n_tr + n_va])
    x = torch.from_numpy(tr.data).permute(0, 3, 1, 2).contiguous()
    y = torch.tensor(tr.targets)
    tr_idx = torch.from_numpy(np.concatenate(tr_idx))
    va_idx = torch.from_numpy(np.concatenate(va_idx))
    d = {"train_x": x[tr_idx], "train_y": y[tr_idx], "val_x": x[va_idx], "val_y": y[va_idx],
         "test_x": torch.from_numpy(te.data).permute(0, 3, 1, 2).contiguous(),
         "test_y": torch.tensor(te.targets)}
    d = {k: v.to(device) for k, v in d.items()}
    d["classes"] = tr.classes
    assert len(d["train_x"]) == config.NUM_CLASSES * n_tr, "train subset size changed"
    assert len(d["test_x"]) == 10000
    return d


def seed_epoch(seed, epoch, gen):
    s = seed * 100003 + epoch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    gen.manual_seed(s)


@torch.no_grad()
def _predict(model, x_u8, y, to_input, batch):
    """Per-image loss, confidence and prediction."""
    model.eval()
    losses, confs, preds = [], [], []
    for i in range(0, len(x_u8), batch):
        xb, yb = to_input(x_u8[i:i + batch]), y[i:i + batch]
        with torch.autocast(xb.device.type, dtype=torch.float16, enabled=xb.is_cuda):
            logits = model(xb).float()
        losses.append(F.cross_entropy(logits, yb, reduction="none"))
        c, p = logits.softmax(1).max(1)
        confs.append(c)
        preds.append(p)
    if not losses:
        z = torch.zeros(0, device=y.device)
        return z, z.clone(), torch.zeros(0, dtype=torch.long, device=y.device)
    return torch.cat(losses), torch.cat(confs), torch.cat(preds)


def _metrics(loss, conf, pred, y, n_bins):
    ok = (pred == y).float()
    ece = 0.0
    edges = torch.linspace(0, 1, n_bins + 1, device=conf.device)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.float().mean().item() * abs(ok[m].mean().item() - conf[m].mean().item())
    counts = torch.bincount(y, minlength=config.NUM_CLASSES).clamp(min=1)
    per_class = torch.zeros(config.NUM_CLASSES, device=y.device).index_add_(0, y, ok) / counts
    return {"loss": loss.sum().item() / len(y), "acc": ok.mean().item(), "ece": ece,
            "mean_conf": conf.mean().item(), "per_class": per_class.tolist(), "pred": pred}


@torch.no_grad()
def evaluate(model, x_u8, y, to_input, n_bins=15, batch=1000, distributed=False):
    """With distributed=True every rank must call this: each scores a slice, results are gathered."""
    if not distributed:
        return _metrics(*_predict(model, x_u8, y, to_input, batch), y, n_bins)
    rank, world = dist.get_rank(), dist.get_world_size()
    n = len(y)
    per = (n + world - 1) // world
    lo, hi = min(n, rank * per), min(n, (rank + 1) * per)
    loss, conf, pred = _predict(model, x_u8[lo:hi], y[lo:hi], to_input, batch)
    part = torch.zeros(3, per, device=y.device)
    part[0, :hi - lo] = loss
    part[1, :hi - lo] = conf
    part[2, :hi - lo] = pred.float()
    parts = [torch.empty_like(part) for _ in range(world)]
    dist.all_gather(parts, part)
    full = torch.cat(parts, 1)[:, :n]
    return _metrics(full[0], full[1], full[2].long(), y, n_bins)


@torch.no_grad()
def activation_stats(model, x):
    model.eval()
    mods = [(short_name(n), m) for n, m in model.named_modules() if getattr(m, "REPORTS_STATS", False)]
    for _, m in mods:
        m.stats_enabled = True
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.is_cuda):
        model(x)
    out = {n: {k: round(float(v), 4) for k, v in m.stats.items()} for n, m in mods}
    for _, m in mods:
        m.stats_enabled = False
    return out


class GradStats:
    """Per layer group: sampled gradient norms and the relative weight change over the epoch."""

    def __init__(self, model):
        self.groups = {}
        for n, p in model.named_parameters():
            self.groups.setdefault(group_key(n), []).append(p)
        self.w0 = {g: [p.detach().float().clone() for p in ps] for g, ps in self.groups.items()}
        self.samples = []

    def sample(self):  # call after scaler.unscale_, before clipping
        norms = []
        for ps in self.groups.values():
            sq = [p.grad.float().pow(2).sum() for p in ps if p.grad is not None]
            norms.append(torch.stack(sq).sum() if sq else torch.zeros((), device=ps[0].device))
        v = torch.stack(norms).sqrt()
        if torch.isfinite(v).all():
            self.samples.append(v)

    def finish(self):
        S = torch.stack(self.samples).cpu() if self.samples else None
        out = {}
        for k, (g, ps) in enumerate(self.groups.items()):
            w = sum(p.detach().float().pow(2).sum() for p in ps).sqrt().item()
            dw = sum((p.detach().float() - w0).pow(2).sum() for p, w0 in zip(ps, self.w0[g])).sqrt().item()
            e = {"w": round(w, 3), "upd_ratio": round(dw / max(w, 1e-12), 5)}
            if S is not None:
                v = S[:, k]
                gm = v.mean().item()
                e["grad_mean"] = round(gm, 5)
                e["grad_p95"] = round(v.quantile(0.95).item(), 5)
                var = v.var(unbiased=True).item() if len(v) > 1 else 0.0
                e["grad_snr"] = round(gm * gm / max(var, 1e-12), 3)
            out[g] = e
        return out


def save_branch(path, epoch, model, opt, scaler):
    names = {id(p): n for n, p in model.named_parameters()}
    opt_state = {names[id(p)]: {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in s.items()}
                 for p, s in opt.state.items() if id(p) in names}
    torch.save({"epoch": epoch, "model": model.state_dict(), "opt_state": opt_state,
                "scaler": scaler.state_dict()}, path)


def load_branch(path, model, opt, sched, scaler, steps_per_epoch):
    ck = torch.load(path, map_location="cuda", weights_only=False)
    try:
        model.load_state_dict(ck["model"])
    except RuntimeError as e:
        sys.exit(f"ARCH MISMATCH: the model no longer matches {path}. An architecture change "
                 f"cannot branch; probe it with --from 0.\n{str(e)[:400]}")
    for name, p in model.named_parameters():
        s = ck["opt_state"].get(name)
        if s and "exp_avg" in s and s["exp_avg"].shape == p.shape:
            s = dict(s)
            if torch.is_tensor(s.get("step")):
                s["step"] = s["step"].float().cpu()
            opt.state[p] = s
    scaler.load_state_dict(ck["scaler"])
    sched.last_epoch = ck["epoch"] * steps_per_epoch - 1   # fast-forward the rebuilt schedule
    sched.step()
    return ck["epoch"]


def write_metrics(out, hist, meta, extra=None):
    va = hist["val_acc"]
    best = max(range(len(va)), key=va.__getitem__)
    pct = lambda xs: [round(100 * v, 2) for v in xs]
    r4 = lambda xs: [round(v, 4) for v in xs]
    m = {**meta,
         "val_acc": round(100 * va[best], 3),            # best epoch: optimistic, do not decide on it
         "final_val_acc": round(100 * va[-1], 3),        # decision metric
         "best_epoch": meta["start_epoch"] + best + 1,
         "val_loss": round(hist["val_loss"][best], 4),
         "final_val_loss": round(hist["val_loss"][-1], 4),
         "epochs_done": meta["start_epoch"] + len(va), "epochs": config.EPOCHS,
         "curve_val_acc": pct(va), "curve_val_loss": r4(hist["val_loss"]),
         "curve_train_clean_acc": pct(hist["train_clean_acc"]),
         "curve_train_clean_loss": r4(hist["train_clean_loss"]),
         "curve_train_loss_mix": r4(hist["train_loss_mix"]),
         **(extra or {})}
    tmp = out / "metrics.json.tmp"
    tmp.write_text(json.dumps(m))
    tmp.replace(out / "metrics.json")


def main():
    overrides = apply_overrides()
    import data
    import engine
    from model import MaxVit

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world > 1
    if config.BATCH_SIZE % (2 * world):
        sys.exit(f"BATCH_SIZE {config.BATCH_SIZE} must split into even halves over {world} GPU(s)")
    if ddp:
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl")
    main_proc = rank == 0

    def sync():
        if ddp:
            dist.barrier(device_ids=[rank])

    out = Path(os.environ.get("HARNESS_OUT", ".")).resolve()
    if main_proc:
        out.mkdir(parents=True, exist_ok=True)
    seed = int(os.environ.get("HARNESS_SEED", "0"))
    
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    stop = int(os.environ.get("HARNESS_STOP_EPOCH", config.EPOCHS))
    resume = os.environ.get("HARNESS_RESUME") or None
    dev = torch.device("cuda", rank)
    torch.backends.cudnn.benchmark = True

    if ddp and not main_proc:
        sync()                          # rank 0 downloads / unpacks the data first
    d = load_data(dev)
    if ddp and main_proc:
        sync()

    torch.manual_seed(seed)
    model = MaxVit()
    if ddp and SYNC_BN:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)   # BN sees the full global batch
    model = model.to(dev)
    net = DDP(model, device_ids=[rank], broadcast_buffers=False) if ddp else model
    n_params = sum(p.numel() for p in model.parameters())
    spe = len(d["train_x"]) // config.BATCH_SIZE              # drop_last
    opt, sched = engine.build_optimizer(model, spe)
    scaler = torch.amp.GradScaler("cuda")
    mix = engine.build_mixup()
    start = load_branch(resume, model, opt, sched, scaler, spe) if resume else 0
    if stop <= start:
        sys.exit(f"HARNESS_STOP_EPOCH={stop} must be greater than the start epoch {start}")

    gen = torch.Generator(device=dev)
    clean_idx = torch.arange(0, len(d["train_x"]), CLEAN_TRAIN_STRIDE, device=dev)
    probe_x = data.to_input(d["val_x"][::20][:512])          # spread over all classes
    hooks = harness_hooks()
    meta = {"code_dir": os.getcwd(), "overrides": overrides, "seed": seed, "resume": resume,
            "start_epoch": start, "stop_epoch": stop, "params": n_params, "gpus": world,
            "sync_bn": bool(ddp and SYNC_BN), "batch_size": config.BATCH_SIZE,
            "harness_hooks": hooks}
    hist_keys = ["val_acc", "val_loss", "train_clean_acc", "train_clean_loss", "train_loss_mix"]
    if main_proc and hooks["ema_decay"] > 0:
        hist_keys += ["ema_val_acc", "ema_val_loss"]
    if main_proc and hooks["swa_start"] > 0:
        hist_keys += ["swa_val_acc", "swa_val_loss"]
    hist = {k: [] for k in hist_keys}
    ema = _float_snapshot(model) if main_proc and hooks["ema_decay"] > 0 else None
    swa = _float_snapshot(model) if main_proc and hooks["swa_start"] > 0 else None
    swa_n = 0
    step_no = 0
    if main_proc:
        print(f"params {n_params:,} | epochs {start + 1}..{stop} of {config.EPOCHS} | seed {seed} "
              f"| gpus {world} | batch {config.BATCH_SIZE} | sync_bn {meta['sync_bn']} "
              f"| overrides {overrides}", flush=True)

    dyn = open(out / "dynamics.jsonl", "w") if main_proc else None
    val = None
    try:
        for epoch in range(start + 1, stop + 1):
            t0 = time.time()
            seed_epoch(seed, epoch, gen)          # identical on every rank: batch order, mixup lambda
            perm = torch.randperm(len(d["train_x"]), device=dev, generator=gen)
            if ddp:                               # each rank augments its own share differently
                gen.manual_seed((seed * 100003 + epoch) * 16 + rank + 1)
            net.train()
            gs = GradStats(model) if main_proc else None
            losses, skipped = [], 0
            for it in range(spe):
                idx = perm[it * config.BATCH_SIZE:(it + 1) * config.BATCH_SIZE][rank::world]
                x = data.augment(d["train_x"][idx], gen)
                x, y = mix(x, d["train_y"][idx])
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = engine.loss_fn(net(x), y)
                scaler.scale(loss).backward()     # DDP averages the gradients over the ranks here
                scaler.unscale_(opt)
                if gs is not None and it % STAT_EVERY == 0:
                    gs.sample()
                if getattr(config, "GRAD_CLIP", 0):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
                scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                skipped += int(scaler.get_scale() < scale)
                sched.step()
                losses.append(loss.detach())
                step_no += 1
                if ema is not None:
                    _ema_update(ema, model, hooks["ema_decay"], step_no)
                if swa is not None and epoch >= hooks["swa_start"]:
                    swa_n += 1
                    _swa_update(swa, model, swa_n)
            tl = torch.stack(losses).float().mean()
            if ddp:
                dist.all_reduce(tl)
                tl = tl / world
            train_loss = tl.item()
            train_sec = time.time() - t0

            # ---- evaluation, split over all GPUs
            t1 = time.time()
            if ddp:                               # every rank evaluates with rank 0's BN statistics
                for b in model.buffers():
                    dist.broadcast(b, 0)
            val = evaluate(model, d["val_x"], d["val_y"], data.to_input, distributed=ddp)
            clean = evaluate(model, d["train_x"][clean_idx], d["train_y"][clean_idx], data.to_input,
                             distributed=ddp)

            # ---- EMA / SWA: evaluate averaged weights, then restore the training weights
            avg_val = {}
            if main_proc and (ema is not None or swa is not None):
                raw = _float_snapshot(model)
                for tag, avg in (("ema", ema), ("swa", swa)):
                    if avg is None:
                        continue
                    if tag == "swa" and swa_n == 0:
                        continue
                    _load_float_snapshot(model, avg)
                    if ddp:
                        for b in model.buffers():
                            dist.broadcast(b, 0)
                    av = evaluate(model, d["val_x"], d["val_y"], data.to_input, distributed=ddp)
                    avg_val[tag] = round(av["acc"] * 100, 2)
                    hist[f"{tag}_val_acc"].append(av["acc"])
                    hist[f"{tag}_val_loss"].append(av["loss"])
                _load_float_snapshot(model, raw)
                if ddp:
                    for b in model.buffers():
                        dist.broadcast(b, 0)

            if main_proc:
                act = activation_stats(model, probe_x)
                eval_sec = time.time() - t1
                mem = torch.cuda.max_memory_allocated(dev) / 2 ** 30
                retries = int(torch.cuda.memory_stats(dev).get("num_alloc_retries", 0))
                lr = opt.param_groups[0]["lr"]
                hist["val_acc"].append(val["acc"])
                hist["val_loss"].append(val["loss"])
                hist["train_clean_acc"].append(clean["acc"])
                hist["train_clean_loss"].append(clean["loss"])
                hist["train_loss_mix"].append(train_loss)

                rec = {"epoch": epoch, "lr": lr, "train_sec": round(train_sec, 1),
                       "eval_sec": round(eval_sec, 1),
                       "mem_peak_gib": round(mem, 2), "alloc_retries": retries,
                       "train_loss_mix": round(train_loss, 4),
                       "train_clean_acc": round(clean["acc"], 4), "train_clean_loss": round(clean["loss"], 4),
                       "val_acc": round(val["acc"], 4), "val_loss": round(val["loss"], 4),
                       "gap_pts": round(100 * (clean["acc"] - val["acc"]), 2),
                       "val_ece": round(val["ece"], 4), "val_mean_conf": round(val["mean_conf"], 4),
                       "amp_skipped_steps": skipped,
                       "grads": gs.finish(), "act": act, "averaged_val_acc": avg_val}
                dyn.write(json.dumps(rec) + "\n")
                dyn.flush()
                print(f"{epoch}/{config.EPOCHS} - train: loss {train_loss:.3f}; val: loss {val['loss']:.3f} "
                      f"accuracy {val['acc']:.3f} lr {lr:.3e} | clean_train_acc {clean['acc']:.3f} "
                      f"ece {val['ece']:.3f} | train {train_sec:.0f}s eval {eval_sec:.0f}s "
                      f"| mem {mem:.1f} GiB retries {retries}", flush=True)
                write_metrics(out, hist, meta)
                if start == 0 and epoch in BRANCH_EPOCHS:
                    save_branch(out / f"ckpt_ep{epoch}.pt", epoch, model, opt, scaler)
            sync()
    finally:
        if dyn:
            dyn.close()

    test = None
    tta_val = None
    if stop == config.EPOCHS:
        test = (evaluate_tta(model, d["test_x"], d["test_y"], data.to_input, distributed=ddp)
                if hooks["tta"] else
                evaluate(model, d["test_x"], d["test_y"], data.to_input, distributed=ddp))
        if hooks["tta"] and main_proc:
            tta_val = evaluate_tta(model, d["val_x"], d["val_y"], data.to_input, distributed=ddp)
    if main_proc:
        torch.save(model.state_dict(), out / "state.pt")
        (out / "per_class_val_acc.json").write_text(json.dumps(
            {"classes": d["classes"], "acc": [round(a, 3) for a in val["per_class"]]}))
        extra = {}
        if test is not None:
            extra = {"test_acc": round(100 * test["acc"], 3), "test_loss": round(test["loss"], 4)}
            print(f"test: loss {test['loss']:.3f} accuracy {test['acc']:.3f}", flush=True)
        if tta_val is not None:
            extra["tta_val_acc"] = round(100 * tta_val["acc"], 3)
            extra["tta_val_ece"] = round(tta_val["ece"], 4)
        if hooks["logit_adjust"] == "auto" and main_proc:
            extra["logit_adjust"] = fit_logit_adjust(model, d, data.to_input)
            print(f"logit adjust (in-sample): {extra['logit_adjust']}", flush=True)
        for tag in ("ema", "swa"):
            if hist.get(f"{tag}_val_acc"):
                extra[f"{tag}_final_val_acc"] = round(100 * hist[f"{tag}_val_acc"][-1], 3)
                extra[f"{tag}_best_val_acc"] = round(100 * max(hist[f"{tag}_val_acc"]), 3)
        write_metrics(out, hist, meta, extra)
    sync()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
