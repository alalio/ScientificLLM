"""Promotion logic: decide whether a confirmed exp_N replaces master, and do the swap.

  decide(t)       pure check, no side effects: (ok, reason, info)
  apply(t, info)  archive old master, copy exp_N's code and best run into master, ledger
  cmd_promote(argv)  the `lab promote N` command

Diagnosis-first gate: promotion requires a registered H# anchored to a
Mechanism Card D#, >= MIN_CONFIRM_SEEDS completed full runs of the exact same
recipe (code + train_hash + hooks), a mean gain above the variance-derived,
multiplicity-adjusted threshold, no killed runs and no REFUTED belief for H#.
Killed or single-seed runs can never promote or refute a mechanism.
"""
import json, shutil, statistics, sys, time
from pathlib import Path

from utils import *


def promotion_rule():
    return (f"Promotion: registered H# + D#, >= {MIN_CONFIRM_SEEDS} completed full seeds of one "
            f"recipe, mean Δ > {full_run_threshold()} (multiplicity-adjusted, "
            f"sigma {full_run_sigma():.3f}), mean Δgap <= +{GAP_TOL}, no killed runs, "
            f"no REFUTED belief for H#. Killed/single-seed runs are never evidence.")


def completed_runs(d, hooks=None):
    """Finished (not killed) full runs of exp dir d on its CURRENT code + hooks."""
    h = code_hash(d)
    hooks = effective_hooks(hooks)
    want = run_hooks(hooks)
    runs = []
    for r in sorted((Path(d) / "runs").glob("full_s*")):
        m = read_json(r / "metrics.json")
        rh = read_json(r / "HOOKS") or m.get("harness_hooks") or {}
        rh = {k: str(v) for k, v in rh.items() if v}
        if (m and m.get("epochs_done") == EPOCHS and not (r / "KILLED").exists()
                and (r / "CODE_HASH").exists() and (r / "CODE_HASH").read_text().strip() == h
                and rh == {k: str(v) for k, v in want.items()}):
            runs.append((r, m))
    return runs


def _recipe_confirms(t, h, sig, th):
    return [r for r in ledger_tail(2000)
            if r.get("kind") == "confirm" and str(r.get("target")) == str(t)
            and r.get("code_hash") == h and r.get("train_hash") == th
            and r.get("hook_sig", "plain") == sig]


def decide(t):
    """Return (ok, reason, info). info carries everything apply() needs."""
    d = code_dir_of(t)
    if not d.exists():
        return False, f"{d.name} missing", {}
    if session_done():
        return False, "session is DONE (operator must `lab resume` first)", {}
    h, th = code_hash(d), train_hash()
    hooks = effective_hooks()
    sig = hook_signature(hooks)
    runs = completed_runs(d, hooks)
    mm = read_json(MASTER / "run" / "metrics.json") or {}
    mf = mm.get("final_val_acc")
    if mf is None:
        return False, "master has no final_val_acc (baseline missing?)", {}
    if not runs:
        return False, f"exp_{t} has no completed full runs of its current code+hooks ({sig})", {}

    # Diagnosis-first: every confirm must be anchored to a registered H# + D#.
    cf = _recipe_confirms(t, h, sig, th)
    killed = [r for r in cf if r.get("status") in ("killed", "crashed")]
    done = [r for r in cf if r.get("status") == "done" and r.get("delta") is not None]
    seeds = sorted({int(r["seed"]) for r in done})
    hyps = {r.get("hyp") for r in done if r.get("hyp")}
    diags = {r.get("diagnosis") for r in done if r.get("diagnosis")}
    hs = read_json(HYP) or []
    if len(hyps) != 1 or len(diags) != 1:
        return False, ("confirm records have no unique registered H#/D# "
                       "(run `lab hyp new \"claim\" --diagnosis D#`, then `lab confirm ... --hyp H# --diagnosis D#`)"), {}
    hyp, diag = next(iter(hyps)), next(iter(diags))
    if not any(x.get("id") == hyp and x.get("diagnosis") == diag for x in hs):
        return False, f"H# {hyp} is not registered on card {diag}", {}
    if not diagnosis_card(diag):
        return False, f"Mechanism Card {diag} is missing", {}
    if killed:
        return False, (f"{len(killed)} killed/crashed confirm run(s) for this recipe; "
                       "a killed run cannot promote a mechanism"), {}
    if len(seeds) < MIN_CONFIRM_SEEDS or len(runs) < MIN_CONFIRM_SEEDS:
        return False, (f"only {len(seeds)} completed seed(s) ({seeds}); need >= "
                       f"{MIN_CONFIRM_SEEDS} of the exact same recipe"), {}
    bs = [b for b in (read_json(BELIEFS) or []) if b.get("hyp") == hyp and b.get("diagnosis") == diag]
    refuted = [b["id"] for b in bs if b.get("status") == "REFUTED"]
    if refuted:
        return False, f"belief(s) {refuted} for {hyp} are REFUTED; do not promote this mechanism", {}

    finals = [m["final_val_acc"] for _, m in runs]
    mean_final = statistics.mean(finals)
    gain = mean_final - mf
    thr = full_run_threshold(n_tests=tests_since_reset(), k_seeds=len(seeds))
    if gain <= 0:
        return False, f"mean final_val_acc {mean_final:.2f} does not beat master {mf}", {}
    if gain < thr:
        return False, (f"gain {gain:+.2f} <= {thr:+.2f} (measurement noise + "
                       f"{tests_since_reset()} looks; sigma {full_run_sigma():.3f}, {len(seeds)} seeds). "
                       "Not statistically distinguishable from noise."), {}
    mgap = tail_gap(mm)
    gaps = [g for g in (tail_gap(m) for _, m in runs) if g is not None]
    dgap = (statistics.mean(gaps) - mgap) if (gaps and mgap is not None) else None
    if dgap is not None and dgap > GAP_TOL:
        return False, (f"val +{gain:.2f}, but the train-val gap widened by {dgap:+.2f} pts "
                       f"(limit +{GAP_TOL}). The gain comes from fitting more, not generalising better."), {}
    return True, "ok", {"runs": runs, "gain": gain, "dgap": dgap,
                        "seeds": seeds, "hyp": hyp, "diagnosis": diag, "hooks": hooks}


def apply(t, info):
    d, runs = code_dir_of(t), info["runs"]
    hist = ROOT / "history" / time.strftime("%m%d-%H%M%S")
    hist.mkdir(parents=True, exist_ok=True)
    for f in EDITABLE + OWNED:
        if (MASTER / f).exists():
            shutil.copy(MASTER / f, hist / f)
    for f in ("metrics.json", "dynamics.jsonl", "CODE_HASH", "HOOKS"):
        if (MASTER / "run" / f).exists():
            shutil.copy(MASTER / "run" / f, hist / f)
    if (MASTER / "HOOKS").exists():
        shutil.copy(MASTER / "HOOKS", hist / "MASTER_HOOKS")
    for f in EDITABLE:
        shutil.copy(d / f, MASTER / f)
    restore_owned(MASTER)
    (MASTER / "HOOKS").write_text(json.dumps(info.get("hooks") or {}, indent=1))
    best = next((r for r, _ in runs if r.name.startswith("full_s0")), runs[0][0])
    shutil.rmtree(MASTER / "run", ignore_errors=True)
    shutil.copytree(best, MASTER / "run")
    src = str(best.resolve())
    for rec in [r for r in sealed_records() if r.get("out") == src][-1:]:
        seal_append({**{k: v for k, v in rec.items() if k != "ts"},
                     "out": str((MASTER / "run").resolve()), "from": src})
    CODE_MAP.write_text(gen_code_map(MASTER))
    dgap = info["dgap"]
    ledger({"kind": "promote", "target": t, "gain": round(info["gain"], 2),
            "seeds": info["seeds"], "hyp": info["hyp"], "diagnosis": info["diagnosis"],
            "hooks": info.get("hooks") or {}, "hook_sig": hook_signature(info.get("hooks")),
            "d_gap": None if dgap is None else round(dgap, 2),
            "new_master_final_val_acc": read_json(MASTER / "run" / "metrics.json")["final_val_acc"]})
    link_hyp(info["hyp"], f"promote_{t}")
    print(f"PROMOTED exp_{t} ({info['hyp']}/{info['diagnosis']}): gain {info['gain']:+.2f} "
          f"over {len(info['seeds'])} seed(s), Δgap {fmt(dgap)}, hooks {info.get('hooks') or 'none'}. "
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
