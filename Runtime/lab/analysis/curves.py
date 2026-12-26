"""Learning-curve scaling analysis (Framework 1 — `lab curve`).

Question: is 90% a BUDGET problem? Fit val_acc(B) = a - b*B^(-c) (power law)
along two budget axes and report:
  * the asymptote `a`  — the irreducible error at infinite budget;
  * the budget needed for the target (default 90%) if the curve allows it;
  * whether the curve is still rising steeply at the master's final epoch.

It SEPARATES:
  * H-budget     — "curve still rising at ep40; the target needs B* budget
                   (Xx the current one) -> recipe fine, budget binding";
  * H-ceiling    — "curve saturates near the current val well before ep40;
                   no budget reaches the target -> recipe/capacity binding".

Inputs (written by `lab curve`, which owns the GPU runs):
  * the master's own 40-epoch curve (free — already on disk);
  * short from-scratch runs  (curve/<hash>/short_e<E>_s<S>/metrics.json);
  * data-subsample runs      (curve/<hash>/frac<PCT>_s<S>/metrics.json,
                   trained with HARNESS_DATA_FRAC — diagnostic only).
A manifest written by `lab curve` (curve/<hash>/manifest.json) lists them;
without a manifest the script discovers runs by name.

Output: one JSON (--out, default agent_state/analysis/curves.json) with one
belief-ready number per axis, e.g. "curve_at_4x_budget > 0.75".

Usage:  python3 analysis/curves.py [--master-run DIR] [--curve-dir DIR]
                                   [--target PCT] [--out FILE]
"""
import argparse, json, sys
from pathlib import Path


def read_metrics(p):
    p = Path(p)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def fit_powerlaw(xs, ys, c_fixed=None):
    """Least-squares fit of y = a - b * x^(-c) by grid search over c and a
    closed-form 2x2 solve for (a, b) at each c. Pure stdlib.

    c_fixed: with <= 3 points a 3-parameter fit is degenerate (exact for any
    c), so short axes pin c (default 1.0 — the standard learning-curve
    exponent) and fit only (a, b)."""
    best = None
    cs = [c_fixed] if c_fixed is not None else [0.05 * i for i in range(1, 61)]
    for c in cs:                                 # c in [0.05, 3.0]
        # design: y = a*1 - b*x  -> normal equations for (a, b)
        s11 = s12 = s22 = t1 = t2 = 0.0
        n = len(xs)
        for x, y in zip(xs, ys):
            xi = x ** (-c)
            s11 += 1.0
            s12 += -xi
            s22 += xi * xi
            t1 += y
            t2 += -xi * y
        det = s11 * s22 - s12 * s12
        if abs(det) < 1e-12:
            continue
        a = (t1 * s22 - t2 * s12) / det
        b = (s11 * t2 - s12 * t1) / det
        sse = sum((y - (a - b * x ** (-c))) ** 2 for x, y in zip(xs, ys))
        if best is None or sse < best[3]:
            best = (a, b, c, sse)
    if best is None:
        return None
    a, b, c, sse = best
    return {"a": round(a, 3), "b": round(b, 4), "c": round(c, 3), "sse": round(sse, 4),
            "c_fixed": c_fixed is not None}


def budget_for(fit, target):
    """Smallest B with a - b*B^(-c) >= target, or None if the asymptote is
    below the target (no budget reaches it)."""
    if fit is None or fit["a"] <= target:
        return None
    # a - target >= b * B^-c  ->  B >= (b / (a - target))^(1/c)
    return round((fit["b"] / (fit["a"] - target)) ** (1.0 / fit["c"]), 1)


def axis_report(name, points, fit, ref_budget, target, slope_at_ref=None):
    """points: [[B, val_pct], ...]; ref_budget: the current budget (40 epochs
    or 30000 images); slope_at_ref: pts/epoch at the master's final epoch."""
    rep = {"points": points, "fit": fit}
    if fit is None:
        rep["verdict"] = "not enough points to fit"
        return rep
    rep["asymptote"] = fit["a"]
    rep["budget_for_target"] = budget_for(fit, target)
    rep["target"] = target
    rep["val_at_4x_budget"] = round(fit["a"] - fit["b"] * (4 * ref_budget) ** (-fit["c"]), 2)
    rep["ref_budget"] = ref_budget
    if slope_at_ref is not None:
        rep["slope_at_ref"] = slope_at_ref          # pts per epoch at ep40
        rep["rising_at_ref"] = slope_at_ref > 0.05  # pts/epoch threshold
    if rep.get("rising_at_ref") is True and rep["budget_for_target"] is not None:
        rep["verdict"] = (f"H-budget plausible: curve still rising at the reference budget; "
                          f"reaching {target}% needs B={rep['budget_for_target']} "
                          f"({rep['budget_for_target'] / ref_budget:.1f}x current); "
                          f"asymptote {fit['a']}")
    elif fit["a"] < target - 2:
        rep["verdict"] = (f"H-ceiling plausible: asymptote {fit['a']} < {target}% — no budget "
                          f"on this axis reaches the target; recipe/capacity binding")
    else:
        rep["verdict"] = (f"ambiguous: asymptote {fit['a']} vs target {target}% — "
                          f"register a belief on curve_at_4x_budget instead")
    return rep


def main():
    ap = argparse.ArgumentParser(prog="curves.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--master-run", default=None, help="master run dir (default master/run)")
    ap.add_argument("--curve-dir", default=None, help="curve runs root (default Runtime/lab/curve)")
    ap.add_argument("--target", type=float, default=90.0, help="target val_acc in pct (default 90)")
    ap.add_argument("--out", default=None, help="output JSON")
    a = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent.parent
    master_run = Path(a.master_run) if a.master_run else repo / "Runtime" / "lab" / "master" / "run"
    curve_dir = Path(a.curve_dir) if a.curve_dir else repo / "Runtime" / "lab" / "curve"
    out = Path(a.out) if a.out else repo / "Runtime" / "agent_state" / "analysis" / "curves.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    mm = read_metrics(master_run / "metrics.json")
    if not mm:
        sys.exit(f"no master metrics at {master_run / 'metrics.json'}")
    master_curve = mm.get("curve_val_acc") or []
    if not master_curve:
        sys.exit("master metrics have no curve_val_acc")
    n_tr = 300 * 100                                # TRAIN_IMAGES_PER_CLASS * NUM_CLASSES
    data_frac = mm.get("data_frac", 1.0)            # meta written by train.py

    # ---- discover curve runs (newest manifest first, then by name)
    manifest = read_metrics(curve_dir / "manifest.json")
    if not manifest:
        ms = sorted(curve_dir.glob("*/manifest.json"),
                    key=lambda p: p.stat().st_mtime) if curve_dir.exists() else []
        manifest = read_metrics(ms[-1]) if ms else {}
    runs = manifest.get("runs")
    if not runs:
        runs = []
        for d in sorted(curve_dir.glob("*")):
            for sub in sorted(d.glob("*")):
                m = read_metrics(sub / "metrics.json")
                if not m:
                    continue
                name = sub.name
                if name.startswith("short_e") and m.get("epochs_done") == int(name.split("_")[0][7:]):
                    runs.append({"role": "short", "epochs": int(name.split("_")[0][7:]),
                                 "seed": int(name.split("_s")[1]), "metrics": str(sub / "metrics.json")})
                elif name.startswith("frac") and m.get("epochs_done") == 40:
                    pct = int(name.split("_")[0][4:])
                    runs.append({"role": "frac", "frac": pct / 100,
                                 "seed": int(name.split("_s")[1]), "metrics": str(sub / "metrics.json")})

    # ---- steps axis: the master's own 40-ep curve (free, one point per
    # epoch) + short-run anchors (same seed => same values, deduped below)
    steps = [[e, master_curve[e - 1]] for e in range(1, len(master_curve) + 1)
             if master_curve[e - 1] is not None]
    for r in runs:
        if r.get("role") != "short":
            continue
        m = read_metrics(r["metrics"])
        if not m or not m.get("curve_val_acc"):
            continue
        e = r["epochs"]
        steps.append([e, round(m["curve_val_acc"][e - 1], 2)])
    steps = sorted(set(tuple(s) for s in steps))
    steps = [[b, v] for b, v in steps]
    fit_steps = fit_powerlaw([s[0] for s in steps], [s[1] for s in steps]) if len(steps) >= 3 else None
    slope40 = (round(master_curve[-1] - master_curve[-4], 3) / 3
               if len(master_curve) >= 4 else None)
    steps_rep = axis_report("steps", steps, fit_steps, 40, a.target, slope_at_ref=slope40)

    # ---- data axis: frac runs + master (frac 1.0)
    data_pts = {}
    for r in runs:
        if r.get("role") != "frac":
            continue
        m = read_metrics(r["metrics"])
        if not m or m.get("final_val_acc") is None:
            continue
        f = r.get("frac") or (m.get("data_frac") or 1.0)
        data_pts.setdefault(round(f, 3), []).append(m["final_val_acc"])
    data_pts.setdefault(round(float(data_frac), 3), []).append(mm["final_val_acc"])
    data = [[int(round(f * n_tr)), round(sum(v) / len(v), 2)]
            for f, v in sorted(data_pts.items())]
    # 25/50/100% => 3 points: a 3-parameter fit is degenerate, pin c = 1.
    fit_data = (fit_powerlaw([d[0] for d in data], [d[1] for d in data],
                             c_fixed=None if len(data) >= 5 else 1.0)
                if len(data) >= 3 else None)
    data_rep = axis_report("data", data, fit_data, n_tr, a.target)

    result = {"master_run": str(master_run), "master_final_val_acc": mm.get("final_val_acc"),
              "master_curve_len": len(master_curve), "target": a.target,
              "steps": steps_rep, "data": data_rep,
              "note": "steps axis: B = epochs from scratch (master curve is free); "
                      "data axis: B = training images (HARNESS_DATA_FRAC subsamples). "
                      "Fit: val_acc(B) = a - b*B^(-c). Hints are decision rules, not "
                      "conclusions — register a belief per axis."}
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1)[:3000])
    print(f"(saved to {out})")


if __name__ == "__main__":
    main()