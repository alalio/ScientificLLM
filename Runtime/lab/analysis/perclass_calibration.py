#!/usr/bin/env python3
"""perclass_calibration.py — per-class accuracy + calibration (ECE) of a checkpoint.

Part of the evidence dashboard: shows WHERE accuracy and confidence break down,
not just the scalar val acc. Overall ECE, per-class accuracy spread, and the
worst/best classes by accuracy and by miscalibration. Standalone (stdlib + numpy
+ torch), reuses errors.py loaders. Run by `lab calib` / `lab landscape`.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from errors import load_data, build_model, load_ckpt


def ece(conf, correct, n_bins=15):
    """Expected Calibration Error over `n_bins` equal-width confidence bins."""
    edges = np.linspace(0, 1, n_bins + 1)
    e, n = 0.0, len(conf)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            e += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def main():
    ap = argparse.ArgumentParser(prog="perclass_calibration")
    ap.add_argument("--run", required=True, help="run dir with state.pt")
    ap.add_argument("--code", required=True, help="model code dir (master)")
    ap.add_argument("--images", type=int, default=10000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run, code = Path(a.run), Path(a.code)
    if not (run / "state.pt").exists():
        sys.exit(f"{run}/state.pt missing")
    torch.set_num_threads(2)
    sys.path.insert(0, str(code))
    d, config = load_data(code, a.images)
    model = build_model(code)
    load_ckpt(run / "state.pt", model)
    model.eval()
    y = d["val_y"]
    probs = []
    with torch.no_grad():
        for i in range(0, len(y), 500):
            probs.append(model(d["val_x"][i:i + 500]).float().softmax(1))
    p = torch.cat(probs)
    conf, pred = p.max(1)
    conf, pred, yn = conf.numpy(), pred.numpy(), y.numpy()
    correct = (pred == yn).astype(float)
    classes = d["classes"]
    nc = len(classes)
    per_acc, per_ece = {}, {}
    for c in range(nc):
        m = yn == c
        if m.sum():
            per_acc[classes[c]] = round(100 * float(correct[m].mean()), 2)
            per_ece[classes[c]] = round(ece(conf[m], correct[m], 10), 4)
    worst = sorted(per_acc, key=per_acc.get)[:10]
    miscal = sorted(per_ece, key=per_ece.get, reverse=True)[:10]
    accs = list(per_acc.values())
    out = {
        "val_acc": round(100 * float(correct.mean()), 3),
        "mean_conf": round(float(conf.mean()), 4),
        "ece_overall": round(ece(conf, correct, 15), 4),
        "per_class_acc_std": round(float(np.std(accs)), 2),
        "worst_classes": {c: per_acc[c] for c in worst},
        "most_miscalibrated": {c: per_ece[c] for c in miscal},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"calib: val_acc {out['val_acc']} | ECE {out['ece_overall']} | mean_conf "
          f"{out['mean_conf']} | per-class acc std {out['per_class_acc_std']}")
    print(f"  worst classes: {out['worst_classes']}")
    print(f"  most miscalibrated: {out['most_miscalibrated']}")


if __name__ == "__main__":
    main()
