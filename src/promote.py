
"""Promotion logic: decide whether a confirmed exp_N replaces master, and do the swap.

  decide(t)   pure check, no side effects: (ok, reason, info)
  apply(t, info)  archive old master, copy exp_N's code and best run into master, seal-forward, ledger
  cmd_promote(argv)  the `lab promote N` command
"""
import shutil, sys, time
from pathlib import Path

from utils import *


def promotion_rule():
    return (f"Promotion needs a mean Δ > 0, Δ > {full_run_threshold()} unless two seeds both beat master, "
            f"and a mean Δgap <= +{GAP_TOL}.")


def completed_runs(d):
    """Finished (not killed) full runs of exp dir d that were trained on d's current code."""
    h = code_hash(d)
    runs = []
    for r in sorted((Path(d) / "runs").glob("full_s*")):
        m = read_json(r / "metrics.json")
        if (m and m.get("epochs_done") == EPOCHS and not (r / "KILLED").exists()
                and (r / "CODE_HASH").exists() and (r / "CODE_HASH").read_text() == h):
            runs.append((r, m))
    return runs


def decide(t):
    """Return (ok, reason, info). info carries everything apply() needs."""
    d = code_dir_of(t)
    if not d.exists():
        return False, f"{d.name} missing", {}
    runs = completed_runs(d)
    if not runs:
        return False, f"exp_{t} has no completed confirm run of its current code", {}
    mm = read_json(MASTER / "run" / "metrics.json") or {}
    mf = mm.get("final_val_acc")
    if mf is None:
        return False, "master has no final_val_acc (baseline missing?)", {}
    finals = [m["final_val_acc"] for _, m in runs]
    mean_final = sum(finals) / len(finals)
    gain = mean_final - mf
    thr = full_run_threshold()
    if gain <= 0:
        return False, f"mean final_val_acc {mean_final:.2f} does not beat master {mf}", {}
    if gain < thr and (len(runs) < 2 or min(finals) <= mf):
        return False, (f"gain {gain:+.2f} is within noise ({thr}). Run: confirm {t} --seeds 1 ... "
                       f"and promote if both seeds beat master."), {}
    mgap = tail_gap(mm)
    gaps = [g for _, m in runs if (g := tail_gap(m)) is not None]
    dgap = (sum(gaps) / len(gaps) - mgap) if (gaps and mgap is not None) else None
    if dgap is not None and dgap > GAP_TOL:
        return False, (f"val +{gain:.2f}, but the train-val gap widened by {dgap:+.2f} pts (limit +{GAP_TOL}). "
                       f"The gain comes from fitting more, not from generalising better."), {}
    return True, "ok", {"runs": runs, "gain": gain, "dgap": dgap}


def apply(t, info):
    d, runs = code_dir_of(t), info["runs"]
    hist = ROOT / "history" / time.strftime("%m%d-%H%M%S")
    hist.mkdir(parents=True, exist_ok=True)
    for f in EDITABLE:
        shutil.copy(MASTER / f, hist / f)
    for f in ("metrics.json", "dynamics.jsonl"):
        if (MASTER / "run" / f).exists():
            shutil.copy(MASTER / "run" / f, hist / f)
    for f in EDITABLE:
        shutil.copy(d / f, MASTER / f)
    best = next((r for r, _ in runs if r.name == "full_s0"), runs[0][0])
    shutil.rmtree(MASTER / "run", ignore_errors=True)
    shutil.copytree(best, MASTER / "run")
    src = str(best.resolve())
    for rec in [r for r in sealed_records() if r.get("out") == src][-1:]:
        seal_append({**{k: v for k, v in rec.items() if k != "ts"},
                     "out": str((MASTER / "run").resolve()), "from": src})
    CODE_MAP.write_text(gen_code_map(MASTER))
    dgap = info["dgap"]
    ledger({"kind": "promote", "target": t, "gain": round(info["gain"], 2), "seeds": len(runs),
            "d_gap": None if dgap is None else round(dgap, 2),
            "new_master_final_val_acc": read_json(MASTER / "run" / "metrics.json")["final_val_acc"]})
    print(f"PROMOTED exp_{t}: gain {info['gain']:+.2f} over {len(runs)} seed(s), Δgap {fmt(dgap)}. "
          f"Old master saved to {hist.relative_to(ROOT)}. CODE_MAP.md refreshed. "
          f"Branch checkpoints now come from the new master.")


def cmd_promote(argv):
    if not argv:
        sys.exit("usage: promote N")
    t = argv[0]
    ok, reason, info = decide(t)
    if not ok:
        sys.exit("REFUSED: " + reason)
    apply(t, info)
