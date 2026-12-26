"""Harness-owned analysis of one run. CPU only, so it never needs the GPUs.

  python analyze.py RUN_DIR [--ckpt state.pt|ckpt_ep20.pt] [--images 5000]

Run it from the code folder that produced RUN_DIR (the harness does this). Prints one JSON object.
Everything is measured on the validation split and on clean (un-augmented) training images.
The test set is sealed and never used here.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import config
from train import activation_stats, apply_overrides, evaluate, group_key, load_data, short_name


def r(v, n=4):
    return round(float(v), n)


def safe(fn, *args):
    try:
        return fn(*args)
    except Exception as e:  # one failing section must not hide the others
        return {"error": f"{type(e).__name__}: {e}"[:300]}


def weight_report(model):
    """Singular-value spectrum and effective/stable rank per layer group.

    stable_rank_frac = (||W||_F^2 / sigma_max^2) / min(m, n) in [0, 1].
    Small values mean spectral collapse: the layer maps into few directions.
    """
    groups = {}
    for name, w in model.state_dict().items():
        if not torch.is_floating_point(w) or w.ndim < 2 or "relative_position" in name:
            continue
        m = w.float().reshape(w.shape[0], -1)
        s = torch.linalg.svdvals(m)
        srank = (s.pow(2).sum() / s[0].pow(2)).item() / min(m.shape)
        # log-spaced spectral decay: slope of log(s) vs rank index
        k = min(64, len(s))
        sq = s[:k].clamp_min(1e-12).log()
        slope = float(np.polyfit(range(k), sq.numpy(), 1)[0]) if k >= 2 else 0.0
        q = [float(v) for v in torch.quantile(
            s.float(), torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32)).tolist()]
        groups.setdefault(group_key(name), []).append(
            (name, s[0].item(), m.norm().item(), srank, slope, q))
    out = {}
    for g, items in groups.items():
        lo = min(items, key=lambda t: t[3])
        out[g] = {"matrices": len(items),
                  "spectral_max": r(max(t[1] for t in items), 3),
                  "fro_mean": r(np.mean([t[2] for t in items]), 3),
                  "stable_rank_frac_mean": r(np.mean([t[3] for t in items]), 3),
                  "stable_rank_frac_min": [lo[0], r(lo[3], 3)],
                  "spectral_decay_slope": r(np.mean([t[4] for t in items]), 4),
                  "singular_quantiles": [r(v, 3) for v in lo[5]]}
    return out


def norm_report(model):
    groups = {}
    for name, m in model.named_modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d, nn.LayerNorm)) and m.weight is not None:
            g = groups.setdefault(group_key(name), {"gamma": [], "rv": [], "momentum": set()})
            g["gamma"].append(m.weight.detach().abs().flatten())
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                g["rv"].append(m.running_var.detach().flatten())
                g["momentum"].add(m.momentum)
    out = {}
    for k, g in groups.items():
        gam = torch.cat(g["gamma"])
        e = {"gamma_mean": r(gam.mean()), "gamma_small_frac": r((gam < 0.05).float().mean())}
        if g["rv"]:
            e["bn_running_var_median"] = r(torch.cat(g["rv"]).median())
            e["bn_momentum"] = sorted(g["momentum"])
        out[k] = e
    return out


def attention_report(model):
    out = {}
    for name, m in model.named_modules():
        if hasattr(m, "relative_position_bias_table"):
            H, D = m.n_heads, m.head_dim
            wq, wk, _ = m.to_qkv.weight.detach().chunk(3, 0)
            out[short_name(name)] = {
                "heads": H, "scale": r(m.scale_factor, 5),
                "q_norm_per_head": [r(v, 3) for v in wq.reshape(H, D, -1).norm(dim=(1, 2))],
                "k_norm_per_head": [r(v, 3) for v in wk.reshape(H, D, -1).norm(dim=(1, 2))],
                "rel_bias_std": r(m.relative_position_bias_table.std()),
            }
    return out


def head_report(model, per_class):
    lin = [m for m in model.pre_cl if isinstance(m, nn.Linear)][-1]
    rn = lin.weight.detach().norm(dim=1)
    e = {"row_norm_mean": r(rn.mean()), "row_norm_cv": r(rn.std() / rn.mean())}
    if per_class is not None:
        e["corr_row_norm_vs_class_acc"] = r(np.corrcoef(rn.numpy(), np.array(per_class))[0, 1], 3)
    return e


def data_report(model, d, n_images):
    import data
    step = max(1, len(d["val_x"]) // n_images)
    x, y = d["val_x"][::step][:n_images], d["val_y"][::step][:n_images]
    ev = evaluate(model, x, y, data.to_input, batch=250)
    nc, cls = config.NUM_CLASSES, d["classes"]
    conf = torch.zeros(nc, nc).index_put_((y, ev["pred"]), torch.ones(len(y)), accumulate=True)
    conf.fill_diagonal_(0)
    top = torch.topk(conf.flatten(), 10)
    pc = torch.tensor(ev["per_class"])
    order = pc.argsort()
    return {
        "images": len(y), "images_per_class": len(y) // nc,
        "acc": r(ev["acc"]), "loss": r(ev["loss"]), "ece": r(ev["ece"]), "mean_conf": r(ev["mean_conf"]),
        "worst_classes": [[cls[i], r(pc[i], 3)] for i in order[:8].tolist()],
        "best_classes": [[cls[i], r(pc[i], 3)] for i in order[-5:].tolist()],
        "top_confusions": [{"true": cls[i // nc], "pred": cls[i % nc], "count": int(v)}
                           for v, i in zip(top.values.tolist(), top.indices.tolist()) if v > 0],
        "activations": activation_stats(model, data.to_input(x[:256])),
    }, ev["per_class"]


def class_gap_report(model, d, n_images, val_per_class):
    """Clean-train vs val accuracy per class: which classes are memorised rather than learned."""
    import data
    if "train_x" not in d or "train_y" not in d:
        return {"error": "load_data() returned no train_x/train_y"}
    step = max(1, len(d["train_x"]) // n_images)
    x, y = d["train_x"][::step][:n_images], d["train_y"][::step][:n_images]
    ev = evaluate(model, x, y, data.to_input, batch=250)
    tr, va, cls = np.array(ev["per_class"]), np.array(val_per_class), d["classes"]
    gap = (tr - va) * 100
    order = gap.argsort()
    return {
        "train_images": len(y), "clean_train_acc": r(ev["acc"]), "clean_train_loss": r(ev["loss"]),
        "gap_pts_mean": r(gap.mean(), 2), "gap_pts_std": r(gap.std(), 2),
        "most_memorised": [{"class": cls[i], "train": r(tr[i], 3), "val": r(va[i], 3), "gap_pts": r(gap[i], 1)}
                           for i in order[::-1][:8].tolist()],
        "least_memorised": [{"class": cls[i], "train": r(tr[i], 3), "val": r(va[i], 3), "gap_pts": r(gap[i], 1)}
                            for i in order[:5].tolist()],
        "corr_gap_vs_val_acc": r(np.corrcoef(gap, va)[0, 1], 3),
        "classes_train_ge_95_val_le_60": int(((tr >= 0.95) & (va <= 0.60)).sum()),
    }


def _logits(model, x_u8, y, to_input, batch=250):
    """Return float logits and labels on CPU (no grad, eval mode)."""
    model.eval()
    ls, ys = [], []
    for i in range(0, len(x_u8), batch):
        with torch.no_grad():
            ls.append(model(to_input(x_u8[i:i + batch])).float().cpu())
        ys.append(y[i:i + batch].cpu())
    return torch.cat(ls), torch.cat(ys)


def _ece(logits, y, n_bins=15):
    p = logits.softmax(1)
    conf, pred = p.max(1)
    ok = (pred == y).float()
    ece = 0.0
    edges = torch.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.float().mean().item() * abs(ok[m].mean().item() - conf[m].mean().item())
    return ece


def calibration_report(model, d, n_images):
    """Temperature scale and per-class logit-bias diagnostic (CPU).

    Both fits are in-sample on the validation split: they are upper bounds on
    the gain available from calibration, not unbiased estimates.
    """
    x, y = d["val_x"], d["val_y"]
    step = max(1, len(x) // n_images)
    logits, y = _logits(model, x[::step][:n_images], y[::step][:n_images],
                        __import__("data").to_input)
    e0 = _ece(logits, y)
    best = min(((T, _ece(logits / T, y)) for T in np.arange(0.5, 2.51, 0.05)),
               key=lambda t: t[1])
    # Per-class bias: gradient ascent on log-likelihood (in-sample bound)
    bias = torch.zeros(config.NUM_CLASSES)
    for _ in range(30):
        p = (logits + bias).softmax(1)
        onehot = torch.zeros_like(p).scatter_(1, y[:, None], 1.0)
        g = (onehot - p).sum(0)
        bias += 0.5 * g / (len(y) / config.NUM_CLASSES)
    return {"ece": r(e0), "opt_temperature": r(best[0], 3),
            "ece_at_opt_temp": r(best[1]),
            "bias_fit_std": r(bias.std(), 4),
            "bias_fit_acc": r(((logits + bias).argmax(1) == y).float().mean()),
            "bias_fit_ece": r(_ece(logits + bias, y)),
            "mean_logit_std": r(logits.std(dim=1).mean()),
            "in_sample_warning": "temperature and bias are fitted on val: upper bound only"}


def gradient_report(run):
    """Gradient SNR / noise scale and relative update ratio over the whole run.

    GradStats writes grad_mean, grad_p95, grad_snr and upd_ratio into
    dynamics.jsonl. Older runs have only grad_mean/upd_ratio; missing keys are
    skipped so historical checkpoints remain analysable.
    """
    p = run / "dynamics.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    groups = {}
    for row in rows:
        for g, v in (row.get("grads") or {}).items():
            d = groups.setdefault(g, {"snr": [], "noise": [], "upd": [], "grad": []})
            if v.get("grad_snr") is not None:
                d["snr"].append(v["grad_snr"])
            if v.get("grad_p95") is not None and v.get("grad_mean"):
                d["noise"].append((v["grad_p95"] - v["grad_mean"]) / max(v["grad_mean"], 1e-9))
            if v.get("upd_ratio") is not None:
                d["upd"].append(v["upd_ratio"])
            if v.get("grad_mean") is not None:
                d["grad"].append(v["grad_mean"])
    out = {}
    for g, d in groups.items():
        e = {"epochs": len(d["upd"])}
        if d["snr"]:
            e["grad_snr_mean"] = r(np.mean(d["snr"]), 3)
        if d["noise"]:
            e["grad_noise_ratio_mean"] = r(np.mean(d["noise"]), 3)
        if d["upd"]:
            e["upd_ratio_first"] = r(d["upd"][0], 5)
            e["upd_ratio_last"] = r(d["upd"][-1], 5)
            e["upd_ratio_min"] = r(min(d["upd"]), 5)
        if d["grad"]:
            e["grad_mean_first"] = r(d["grad"][0], 4)
            e["grad_mean_last"] = r(d["grad"][-1], 4)
        out[g] = e
    snrs = [v["grad_snr_mean"] for v in out.values() if "grad_snr_mean" in v]
    noises = [v["grad_noise_ratio_mean"] for v in out.values() if "grad_noise_ratio_mean" in v]
    return {"grad_snr_mean": r(np.mean(snrs), 3) if snrs else None,
            "grad_noise_ratio_mean": r(np.mean(noises), 3) if noises else None,
            "dead_groups": [g for g, v in out.items()
                            if v.get("upd_ratio_last", 1) < 1e-4],
            "groups": out}


def sharpness_report(model, d, run, steps=8, images=128):
    """Top Hessian eigenvalue of the clean training loss via power iteration.

    Uses a random Rademacher vector v, Hv = grad(grad(loss) . v) with the model
    in eval mode (BatchNorm frozen), on a fixed mini-batch. `lambda_max * lr`
    is the effective sharpness relative to a step of size lr.
    """
    model.eval()
    import data
    x, y = d["train_x"][:images], d["train_y"][:images]
    xb = data.to_input(x)
    dyn = Path(run) / "dynamics.jsonl"
    lr = config.BASE_LEARNING_RATE
    if dyn.exists():
        try:
            lr = json.loads(dyn.read_text().splitlines()[-1])["lr"]
        except Exception:
            pass
    params = [p for p in model.parameters() if p.requires_grad]
    v = [torch.randint_like(p, 0, 2).float().mul_(2).sub_(1) for p in params]
    vn = sum(t.pow(2).sum() for t in v).sqrt()
    v = [t / vn for t in v]
    t0, lam = time.time(), 0.0
    for _ in range(steps):
        with torch.enable_grad():
            loss = torch.nn.functional.cross_entropy(model(xb), y)
            g = torch.autograd.grad(loss, params, create_graph=True)
            hv = torch.autograd.grad(
                sum((gi * vi).sum() for gi, vi in zip(g, v)), params)
        dot = sum((hi * vi).sum() for hi, vi in zip(hv, v)).item()
        hn = sum(hi.pow(2).sum() for hi in hv).sqrt()
        if not torch.isfinite(torch.tensor(hn)) or hn.item() < 1e-12:
            break
        v = [hi / hn for hi in hv]
        lam = hn.item()
        if time.time() - t0 > 90:
            break
    return {"lambda_max": r(lam, 4), "power_steps": steps,
            "effective_sharpness": r(lam * lr, 4), "lr": lr,
            "images": images, "batch_note": "Hessian of clean-train CE at final weights, eval mode"}


def spectral_trajectory(run, model, d):
    """Effective-rank trajectory across branch checkpoints (ep10/20/30/state)."""
    out = []
    for name in ("ckpt_ep10.pt", "ckpt_ep20.pt", "ckpt_ep30.pt", "state.pt"):
        p = run / name
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        state = ck["model"] if isinstance(ck, dict) and "model" in ck and "opt_state" in ck else ck
        try:
            model.load_state_dict(state)
        except RuntimeError:
            continue
        wr = weight_report(model)
        lo = min(((v["stable_rank_frac_min"][1], g, v["stable_rank_frac_min"][0])
                  for g, v in wr.items()), default=None)
        out.append({"ckpt": name,
                    "min_stable_rank_frac": r(lo[0], 3) if lo else None,
                    "group": lo[1] if lo else None,
                    "matrix": lo[2] if lo else None})
    return out


def dynamics_report(run):
    p = run / "dynamics.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    va = np.array([x["val_acc"] for x in rows]) * 100
    gp = np.array([x["gap_pts"] for x in rows], dtype=float)
    k = min(5, len(rows))
    slope = float(np.polyfit(range(k), va[-k:], 1)[0]) if k >= 2 else 0.0
    k10 = min(10, len(rows))
    gap_slope = float(np.polyfit(range(k10), gp[-k10:], 1)[0]) if k10 >= 2 else 0.0
    picks = sorted({0, len(rows) // 4, len(rows) // 2, 3 * len(rows) // 4, len(rows) - 1})
    snaps = {}
    for i in picks:
        x = rows[i]
        snaps[x["epoch"]] = {
            "val_acc": r(100 * x["val_acc"], 2), "train_clean_acc": r(100 * x["train_clean_acc"], 2),
            "gap_pts": x["gap_pts"], "ece": x["val_ece"], "lr": x["lr"],
            "grads": {g: {"grad_mean": v.get("grad_mean"), "upd_ratio": v["upd_ratio"]}
                      for g, v in x["grads"].items()},
        }
    first = lambda thr: next((rows[i]["epoch"] for i in range(len(rows)) if gp[i] > thr), None)
    return {"epochs": [rows[0]["epoch"], rows[-1]["epoch"]],
            "best_epoch": rows[int(va.argmax())]["epoch"], "best_val_acc": r(va.max(), 2),
            "final_val_acc": r(va[-1], 2), "slope_last5_pts_per_epoch": r(slope, 3),
            "still_climbing": slope > 0.1,
            "gap_last3_pts": r(gp[-3:].mean(), 2),              # the number promote compares
            "gap_slope_last10_pts_per_epoch": r(gap_slope, 3),
            "gap_first_epoch_above": {"5": first(5), "10": first(10), "20": first(20)},
            "amp_skipped_steps": int(sum(x["amp_skipped_steps"] for x in rows)),
            "snapshots": snaps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--ckpt", default="state.pt")
    ap.add_argument("--images", type=int, default=5000)
    ap.add_argument("--no-hessian", action="store_true")
    ap.add_argument("--no-trajectory", action="store_true")
    a = ap.parse_args()
    run = Path(a.run_dir)
    meta = json.loads((run / "metrics.json").read_text()) if (run / "metrics.json").exists() else {}
    apply_overrides(meta.get("overrides") or {})   # probes run with --set: rebuild the same config
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    from model import MaxVit
    model = MaxVit()
    ck = torch.load(run / a.ckpt, map_location="cpu", weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck and "opt_state" in ck else ck
    model.load_state_dict(state)                   # SyncBatchNorm and BatchNorm share their keys
    model.eval()
    d = load_data(torch.device("cpu"))

    out = {"run": str(run), "ckpt": a.ckpt,
           "meta": {k: meta.get(k) for k in ("final_val_acc", "val_acc", "best_epoch", "epochs_done",
                                             "params", "overrides", "seed", "resume", "gpus", "batch_size",
                                             "harness_hooks")}}
    out["weights"] = safe(weight_report, model)
    out["norms"] = safe(norm_report, model)
    out["attention"] = safe(attention_report, model)
    dr = safe(data_report, model, d, a.images)
    if isinstance(dr, tuple):
        out["val"], per_class = dr
        out["class_gap"] = safe(class_gap_report, model, d, a.images, per_class)
    else:
        out["val"], per_class = dr, None
    out["head"] = safe(head_report, model, per_class)
    out["dynamics"] = safe(dynamics_report, run)
    out["gradient"] = safe(gradient_report, run)
    out["calibration"] = safe(calibration_report, model, d, a.images)
    if isinstance(out["calibration"], dict):
        out["val"].update({k: v for k, v in out["calibration"].items()
                           if k in ("opt_temperature", "ece_at_opt_temp", "bias_fit_std",
                                    "bias_fit_acc", "bias_fit_ece", "mean_logit_std")})
    if not a.no_hessian:
        out["sharpness"] = safe(sharpness_report, model, d, run)
    if not a.no_trajectory:
        out["spectral_trajectory"] = safe(spectral_trajectory, run, model, d)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
