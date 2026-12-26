#!/usr/bin/env python3
"""Extract the frontier peak-vs-master margin for belief testing.

Reads agent_state/analysis/frontier.json (the `lab frontier` MEASURE output) and
writes a small result JSON with the peak margin at the TOP LEVEL so belief.py's
extract_metric finds it unambiguously (frontier.json nests peak/master_cell, and
a bare 'val_acc' would resolve to the first cell, not the peak).

Usage:
    python3 -I analysis/frontier_belief.py FRONTIER_JSON OUT_JSON

peak_margin = peak.val_acc - master_cell.val_acc   (the H-variance decision quantity)
peak_gap_margin = peak.gap - master_cell.gap        (the promotion gap-rule quantity)

This is a MEASURE-framework consumer, not a tuning probe: it reads an existing
measurement and re-emits one number for the belief registry. It runs no training.
"""
import json
import sys


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: frontier_belief.py FRONTIER_JSON OUT_JSON")
    src, dst = sys.argv[1], sys.argv[2]
    with open(src) as f:
        d = json.load(f)
    peak = d["peak"]
    master = d["master_cell"]
    out = {
        "peak_margin": round(peak["val_acc"] - master["val_acc"], 4),
        "peak_gap_margin": round(peak["gap"] - master["gap"], 4),
        "peak_val_acc": peak["val_acc"],
        "master_val_acc": master["val_acc"],
        "peak_gap": peak["gap"],
        "master_gap": master["gap"],
        "floor": d.get("floor"),
        "peak_tag": peak["tag"],
        "master_tag": master["tag"],
        "n_cells": d.get("n_cells"),
    }
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()