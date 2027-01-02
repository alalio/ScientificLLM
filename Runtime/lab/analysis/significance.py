#!/usr/bin/env python3
"""significance.py — per-sample significance of (run_b vs run_a) on the val set.

Two trained checkpoints, ONE val set, evaluated in a single process so the
per-image predictions are aligned by index for free. Reports:

  * McNemar's test on the paired per-sample correctness (discordant pairs b, c):
    the right test for "do these two FIXED models differ on this test set",
    controlling for evaluation/sampling noise. It cancels the images both agree
    on and spends all power on the few they disagree on — far sharper than
    comparing marginal accuracies.
  * a paired val-set bootstrap 80% CI on Δaccuracy (resample val indices; no
    retraining) — an unbiased eval-noise interval in accuracy points.

It does NOT address training/seed noise: that needs >=2 seeds (branch-reseed).
So this is the within-seed (eval-noise) level; the caller still requires the
effect to replicate across seeds. A branch-probe comparison is reported as a
HINT (epochs_done < EPOCHS) and must not establish a belief on its own.

Standalone (stdlib + numpy + torch), like errors.py; reuses its data/model
loaders. Run by `lab significance`.
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np
import torch

from errors import load_data, build_model, load_ckpt     # same analysis/ dir


def correctness(run, model, d):
    """Per-image correctness (bool) of run/state.pt over the val set, in val order."""
    load_ckpt(run / "state.pt", model)
    model.eval()
    y = d["val_y"]
    preds = []
    with torch.no_grad():
        for i in range(0, len(y), 500):
            preds.append(model(d["val_x"][i:i + 500]).float().argmax(1))
    pred = torch.cat(preds)
    return (pred == y).cpu().numpy().astype(bool)


def mcnemar(a, b):
    """McNemar on paired correctness arrays a (control), b (candidate).
    b_disc = a right & b wrong; c_disc = a wrong & b right. p is two-sided."""
    b_disc = int(np.sum(a & ~b))        # candidate lost these
    c_disc = int(np.sum(~a & b))        # candidate won these
    n = b_disc + c_disc
    if n == 0:
        return b_disc, c_disc, 1.0
    if n >= 25:                          # continuity-corrected chi-square (1 df)
        chi2 = (abs(b_disc - c_disc) - 1) ** 2 / n
        p = math.erfc((chi2 / 2) ** 0.5)         # survival of chi-square_1
    else:                                # exact binomial
        k = min(b_disc, c_disc)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return b_disc, c_disc, round(p, 6)


def paired_bootstrap(a, b, iters=2000, lo_pct=10, hi_pct=90):
    """80% CI for Δacc = acc(b) - acc(a) by resampling the val indices (paired)."""
    n = len(a)
    rng = np.random.default_rng(0)       # fixed -> reproducible
    af, bf = a.astype(float), b.astype(float)
    deltas = np.empty(iters)
    for t in range(iters):
        idx = rng.integers(0, n, n)
        deltas[t] = bf[idx].mean() - af[idx].mean()
    lo, hi = np.percentile(deltas, [lo_pct, hi_pct])
    return round(float(deltas.mean()) * 100, 3), round(float(lo) * 100, 3), round(float(hi) * 100, 3)


def epochs_of(run):
    m = run / "metrics.json"
    if m.exists():
        try:
            return json.loads(m.read_text()).get("epochs_done")
        except Exception:
            pass
    return None


def main():
    ap = argparse.ArgumentParser(prog="significance")
    ap.add_argument("--run-a", required=True, help="control run dir (e.g. master/run)")
    ap.add_argument("--run-b", required=True, help="candidate run dir (exp_N full run)")
    ap.add_argument("--code", required=True, help="model code dir (master)")
    ap.add_argument("--images", type=int, default=10000)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=40, help="EPOCHS; a run below this is a probe/hint")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    run_a, run_b, code = Path(a.run_a), Path(a.run_b), Path(a.code)
    for r in (run_a, run_b):
        if not (r / "state.pt").exists():
            sys.exit(f"{r}/state.pt missing (need a final checkpoint for both runs)")

    torch.set_num_threads(2)
    sys.path.insert(0, str(code))
    d, _ = load_data(code, a.images)
    model = build_model(code)

    ca = correctness(run_a, model, d)
    cb = correctness(run_b, model, d)
    if len(ca) != len(cb):
        sys.exit("val sets differ in length between runs — cannot pair")

    acc_a, acc_b = float(ca.mean()) * 100, float(cb.mean()) * 100
    b_disc, c_disc, p = mcnemar(ca, cb)
    d_mean, d_lo, d_hi = paired_bootstrap(ca, cb, a.boot)
    ea, eb = epochs_of(run_a), epochs_of(run_b)
    is_full = (ea or 0) >= a.epochs and (eb or 0) >= a.epochs

    out = {
        "run_a": str(run_a), "run_b": str(run_b), "n": int(len(ca)),
        "acc_a": round(acc_a, 3), "acc_b": round(acc_b, 3),
        "delta_acc": round(acc_b - acc_a, 3),
        "mcnemar_b": b_disc, "mcnemar_c": c_disc, "mcnemar_p": p,
        "boot_delta_acc": d_mean, "boot_ci80_lo": d_lo, "boot_ci80_hi": d_hi,
        "boot_excludes_zero": (d_lo > 0 or d_hi < 0),
        # for belief.py source inference: a sub-EPOCHS run is a probe (hint), not a fact
        "epochs_done": min(ea or 0, eb or 0), "is_full": is_full,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    kind = "full" if is_full else "PROBE/HINT"
    print(f"significance [{kind}]: acc {acc_a:.2f} -> {acc_b:.2f} (Δ {acc_b - acc_a:+.2f}); "
          f"McNemar b={b_disc} c={c_disc} p={p:g}; "
          f"bootstrap Δ {d_mean:+.2f} CI80 [{d_lo:+.2f}, {d_hi:+.2f}] "
          f"{'excludes 0' if out['boot_excludes_zero'] else 'straddles 0 (noise)'}")
    if not is_full:
        print("  NOTE: at least one run is a branch probe — this is a HINT about eval noise "
              "only; it cannot establish a belief, and says nothing about seed noise.")


if __name__ == "__main__":
    main()
