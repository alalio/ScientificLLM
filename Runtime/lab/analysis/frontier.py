"""Regularization factorial / bias-variance frontier (Framework 2 — `lab frontier`).

Question: is the train-val gap VARIANCE or BIAS?

`lab frontier` owns the GPU runs (a 2-D grid over augmentation strength x
weight decay, each cell a 5-epoch paired probe from the branch point against
the cached master control). This script reads those cells and maps the
(bias, variance) plane:

  * every cell contributes the pair (train_clean_acc, val_acc) — the last-3
    epoch means of the probe, exactly the quantities the probe verdict uses;
  * the PARETO FRONT is the set of cells not dominated in both coordinates
    (higher train_clean = lower bias; higher val = lower variance cost);
  * the PEAK is the cell with the highest val_acc.

Decision rules (the script prints them as hints; the agent registers a belief
per hint and lets belief.py decide):
  * peak val > control val + noise floor  -> the gap is partly MEMORISATION
    (variance): stronger/different regularisation raises val, the knobs are
    mis-set;
  * train_clean_acc caps across the whole grid (<= control's) and no cell
    beats the control on val -> BIAS/optimisation is binding: no
    regularisation will help;
  * the front's peak sits at the master cell and moving knobs only trades one
    coordinate for the other -> the constraint is STRUCTURAL
    (architecture/schedule/data), not the knobs.

This stays a MEASUREMENT framework (mapping the plane), not a tuning sweep:
the peak cell is only promoted through the normal probe -> confirm -> promote
path. Note the swept knobs are policy-frozen for `lab probe --set`; the
frontier sets them via HARNESS_SET as a harness-owned diagnostic.

Input:  the manifest written by `lab frontier`
        (Runtime/lab/frontier/<hash>/manifest.json) + cell metrics.
Output: one JSON (--out, default agent_state/analysis/frontier.json).

Usage:  python3 analysis/frontier.py [--frontier-dir DIR] [--out FILE]
"""
import argparse, json, sys
from pathlib import Path


def read_json(p):
    p = Path(p)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def last3(m, key):
    cur = m.get(key) or []
    if not cur:
        return None
    tail = cur[-3:]
    return round(sum(tail) / len(tail), 2)


def main():
    ap = argparse.ArgumentParser(prog="frontier.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frontier-dir", default=None,
                    help="frontier runs root (default Runtime/lab/frontier)")
    ap.add_argument("--out", default=None, help="output JSON")
    a = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent.parent
    fdir = Path(a.frontier_dir) if a.frontier_dir else repo / "Runtime" / "lab" / "frontier"
    out = Path(a.out) if a.out else repo / "Runtime" / "agent_state" / "analysis" / "frontier.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    # newest manifest wins (re-runs after a promotion get a new <hash> dir)
    manifests = sorted(fdir.glob("*/manifest.json"),
                       key=lambda p: p.stat().st_mtime) if fdir.exists() else []
    if not manifests:
        sys.exit(f"no frontier manifest under {fdir} (run: lab frontier)")
    man = read_json(manifests[-1])
    floor = man.get("floor")

    cells = []
    for c in man.get("cells", []):
        m = read_json(Path(c["metrics"]) / "metrics.json") if c.get("metrics") else None
        if not m:
            continue
        va, tc = last3(m, "curve_val_acc"), last3(m, "curve_train_clean_acc")
        if va is None or tc is None:
            continue
        cells.append({"tag": c["tag"], "aug": c.get("aug"), "wd": c.get("wd"),
                      "set": c.get("set"), "val_acc": va, "train_clean_acc": tc,
                      "gap": round(tc - va, 2), "metrics": c["metrics"],
                      "is_master_cell": bool(c.get("is_master_cell"))})
    if not cells:
        sys.exit("no usable cell metrics")

    # Pareto front: not dominated in BOTH (train_clean_acc, val_acc)
    front = [c for c in cells
             if not any(o["train_clean_acc"] >= c["train_clean_acc"]
                        and o["val_acc"] >= c["val_acc"]
                        and (o["train_clean_acc"] > c["train_clean_acc"]
                             or o["val_acc"] > c["val_acc"])
                        for o in cells)]
    peak = max(cells, key=lambda c: (c["val_acc"], c["train_clean_acc"]))
    master_cell = next((c for c in cells if c["is_master_cell"]), None)
    ref = master_cell or peak

    hints = {}
    if floor is not None and peak["val_acc"] - ref["val_acc"] > floor:
        hints["H-variance"] = (f"plausible: peak cell {peak['tag']} val {peak['val_acc']} beats "
                               f"the master cell {ref['val_acc']} by more than the floor ±{floor} — "
                               f"the gap is partly memorisation; the regularisation knobs are mis-set")
    max_tc = max(c["train_clean_acc"] for c in cells)
    if max_tc <= ref["train_clean_acc"] and peak["val_acc"] <= ref["val_acc"]:
        hints["H-bias"] = (f"plausible: train_clean_acc caps at {max_tc} across the whole grid "
                           f"(master cell {ref['train_clean_acc']}) and no cell beats it on val — "
                           f"bias/optimisation is binding; no regularisation will help")
    if not hints:
        hints["H-knobs-exhausted"] = (f"plausible: the front's peak ({peak['tag']}: train_clean "
                                      f"{peak['train_clean_acc']}, val {peak['val_acc']}) sits at or "
                                      f"beside the master cell and moving knobs only trades one "
                                      f"coordinate for the other — the constraint is structural")

    result = {"manifest": str(manifests[-1]), "floor": floor,
              "n_cells": len(cells), "cells": cells,
              "pareto_front": [c["tag"] for c in front],
              "peak": peak, "master_cell": master_cell,
              "master_ref": {"val_acc": ref["val_acc"], "train_clean_acc": ref["train_clean_acc"]},
              "hints": hints,
              "note": "cells are 5-epoch paired probes from the branch point; (train_clean_acc, "
                      "val_acc) are last-3-epoch means. Hints are decision rules — register a "
                      "belief per hint. The peak cell is promoted only via probe->confirm->promote."}
    out.write_text(json.dumps(result, indent=1))

    print(f"{'tag':22} {'train_clean':>11} {'val':>7} {'gap':>6}")
    for c in sorted(cells, key=lambda c: -c["val_acc"]):
        star = "*" if c["tag"] == peak["tag"] else ("M" if c["is_master_cell"] else " ")
        print(f"{star}{c['tag']:21} {c['train_clean_acc']:>11} {c['val_acc']:>7} {c['gap']:>6}")
    print(f"pareto front: {', '.join(c['tag'] for c in front)}")
    print(f"peak: {peak['tag']} (val {peak['val_acc']}, train_clean {peak['train_clean_acc']})")
    for k, v in hints.items():
        print(f"  {k}: {v}")
    print(f"(saved to {out})")


if __name__ == "__main__":
    main()