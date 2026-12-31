#!/usr/bin/env python3
"""grad_noise.py — gradient-noise scale of a checkpoint (optimisation dynamics).

Estimates the McCandlish "simple noise scale" B_simple = tr(Sigma)/|G|^2 from two
batch sizes (per-microbatch gradients vs their average), plus a gradient SNR. A
large noise scale / low SNR means the gradient is dominated by sample noise ->
larger batches or more steps help; a small one means the step direction is well
determined -> budget/schedule is the lever, not batch size. Part of the dashboard.

Standalone (stdlib + numpy + torch); reuses errors.py loaders. `lab gradnoise`.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from errors import load_data, build_model, load_ckpt


def flat_grad(model, params, x, yb):
    model.zero_grad(set_to_none=True)
    F.cross_entropy(model(x).float(), yb).backward()
    return torch.cat([(p.grad if p.grad is not None
                       else torch.zeros_like(p)).flatten() for p in params])


def main():
    ap = argparse.ArgumentParser(prog="grad_noise")
    ap.add_argument("--run", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--micro", type=int, default=8, help="number of microbatches")
    ap.add_argument("--batch", type=int, default=256, help="images per microbatch")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run, code = Path(a.run), Path(a.code)
    if not (run / "state.pt").exists():
        sys.exit(f"{run}/state.pt missing")
    torch.set_num_threads(2)
    sys.path.insert(0, str(code))
    d, _ = load_data(code, 10000)
    model = build_model(code)
    load_ckpt(run / "state.pt", model)
    model.train(False)                  # eval mode; dropout is 0 here anyway
    params = [p for p in model.parameters() if p.requires_grad]

    # microbatches drawn from the train subsample (the loss surface lives on train)
    xt, yt = d["train_x"], d["train_y"]
    n = len(xt)
    b = min(a.batch, n // max(1, a.micro))
    grads = []
    for i in range(a.micro):
        sl = slice(i * b, (i + 1) * b)
        if sl.stop > n:
            break
        grads.append(flat_grad(model, params, xt[sl], yt[sl]))
    if len(grads) < 2:
        sys.exit("not enough data for >=2 microbatches")
    G = torch.stack(grads)
    g_small_sq = float((G * G).sum(1).mean())        # mean ||g_i||^2 (batch b)
    g_big = G.mean(0)
    g_big_sq = float((g_big * g_big).sum())          # ||mean g||^2 (batch M*b)
    B_small, B_big = b, b * len(grads)
    denomG = B_big - B_small
    G2 = (B_big * g_big_sq - B_small * g_small_sq) / denomG if denomG else float("nan")
    S = (g_small_sq - g_big_sq) / (1.0 / B_small - 1.0 / B_big)
    b_simple = float(S / G2) if G2 and G2 > 0 else None
    # cosine SNR: mean pairwise cosine of microbatch gradients
    Gn = G / (G.norm(dim=1, keepdim=True) + 1e-12)
    cos = (Gn @ Gn.t())
    m = ~torch.eye(len(grads), dtype=torch.bool)
    snr_cos = float(cos[m].mean())

    out = {"b_simple": None if b_simple is None else round(b_simple, 1),
           "grad_snr_cosine": round(snr_cos, 4),
           "g_big_norm": round(g_big_sq ** 0.5, 5),
           "g_small_sq": round(g_small_sq, 8), "g_big_sq": round(g_big_sq, 8),
           "microbatches": len(grads), "batch": b}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"grad_noise: B_simple {out['b_simple']} | cosine SNR {out['grad_snr_cosine']} "
          f"| |g| {out['g_big_norm']} (over {out['microbatches']} microbatches of {b})")


if __name__ == "__main__":
    main()
