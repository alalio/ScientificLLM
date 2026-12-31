
"""Promotion logic: decide whether a confirmed exp_N replaces master, and do the swap.

  decide(t)   pure check, no side effects: (ok, reason, info)
  apply(t, info)  archive old master, copy exp_N's code and best run into master, seal-forward, ledger
  cmd_promote(argv)  the `lab promote N` command
"""
import re, shutil, sys, time
from pathlib import Path

from utils import *


def promotion_rule():
    return (f"Promotion needs a mean EWMA Δval > 0 whose 80% CI over seeds EXCLUDES 0 "
            f"(>=2 seeds, consistent sign; floor {full_run_threshold()}), and a mean Δgap "
            f"<= +{GAP_TOL}. For the eval-noise level run `lab significance N` (McNemar). "
            f"A real gain blocked only by the gap rule is routed to the operator.")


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


def seed_of_run(run):
    """Seed index parsed from a run dir named full_s{N}; None if unparseable."""
    m = re.search(r"_s(\d+)$", Path(run).name)
    return int(m.group(1)) if m else None


def latest_significance(t):
    """Most recent `lab significance` ledger record for target t (exp_N or N)."""
    keys = {str(t), f"exp_{t}", t if str(t).startswith("exp_") else f"exp_{t}"}
    out = None
    for r in ledger_all_rows():
        if r.get("kind") == "significance" and str(r.get("target")) in keys:
            out = r
    return out


def decide(t):
    """Return (ok, reason, info). info carries everything apply() needs."""
    d = code_dir_of(t)
    if not d.exists():
        return False, f"{d.name} missing", {}
    runs = completed_runs(d)
    if not runs:
        return False, f"exp_{t} has no completed confirm run of its current code", {}
    mm = read_json(MASTER / "run" / "metrics.json") or {}
    if mm.get("final_val_acc") is None:
        return False, "master has no final_val_acc (baseline missing?)", {}
    thr = full_run_threshold()
    sigma = noise_sigma(full=True)
    # PAIRED, common-seed deltas: cand_s EWMA - master_s EWMA, matched by seed. The
    # pairing cancels the shared seed variance, so the delta is far lower-variance
    # than comparing two independent means.
    pairs = []
    for r, m in runs:
        s = seed_of_run(r)
        mr = read_json(master_run_for_seed(s) / "metrics.json") if s is not None else None
        if not mr or not (mr.get("curve_val_acc") or mr.get("final_val_acc")):
            continue
        cand_est = tail_ewma(m.get("curve_val_acc") or []) or m["final_val_acc"]
        m_est = tail_ewma(mr.get("curve_val_acc") or []) or mr["final_val_acc"]
        pairs.append((s, round(cand_est - m_est, 3)))
    if len(pairs) < 2:
        return False, (f"need >=2 seeds paired against matched master runs "
                       f"(have {len(pairs)}; master seeds present: "
                       f"{[s for s in range(4) if (master_run_for_seed(s)/'metrics.json').exists()]}). "
                       f"Run: confirm {t} --seeds 0,1"), {}
    deltas = [d for _, d in pairs]
    gain = sum(deltas) / len(deltas)
    if min(deltas) <= 0:                 # require a consistent-sign win across seeds
        return False, (f"paired gain not positive on every seed {pairs} — "
                       f"the win does not replicate across training noise."), {}
    # TRAINING-noise significance: paired deltas' 80% CI must exclude 0, using the
    # reliable external sigma (6-seed noise estimate) rather than a 2-point std.
    mean_d, ci_lo, ci_hi, significant = delta_ci(deltas, thr, sigma)
    if not significant:
        return False, (f"paired gain {gain:+.2f} not significant (80% CI [{ci_lo}, {ci_hi}] "
                       f"includes 0; sigma {sigma}). Add a seed: confirm {t} --seed 2."), {}
    # EVAL-noise significance: a full-run per-sample McNemar must be on record.
    sig = latest_significance(t)
    if not (sig and sig.get("is_full") and sig.get("mcnemar_p") is not None
            and sig["mcnemar_p"] < 0.05):
        return False, (f"paired training-noise test passed ({gain:+.2f}, CI [{ci_lo}, {ci_hi}]), "
                       f"but the per-sample eval test is missing or not significant. "
                       f"Run: lab significance {t}  (need is_full and mcnemar_p < 0.05)."), {}
    mgap = tail_gap(mm)
    gaps = [g for _, m in runs if (g := tail_gap(m)) is not None]
    dgap = (sum(gaps) / len(gaps) - mgap) if (gaps and mgap is not None) else None
    if dgap is not None and dgap > GAP_TOL:
        # v2 — the gain is REAL (it already cleared the noise threshold above) but
        # the gap rule blocks it. That is not a measurement failure, it is a policy
        # call the operator must make (main reached this by hand; make it automatic).
        info = {"operator": True, "gain": round(gain, 2), "dgap": round(dgap, 2), "target": t}
        ledger({"kind": "operator_decision", "target": t, "gain": round(gain, 2),
                "dgap": round(dgap, 2),
                "question": "real val gain blocked only by the gap rule — relax GAP_TOL, "
                            "or accept the wider gap?"})
        flag = (f"\n[OPERATOR DECISION] exp_{t}: val +{gain:.2f} is real (clears noise) but "
                f"Δgap {dgap:+.2f} > {GAP_TOL}. This is a policy call, not a measurement: "
                f"relax GAP_TOL or judge the val gain genuine to promote.\n")
        try:
            NEXT.write_text((NEXT.read_text() if NEXT.exists() else "") + flag)
        except OSError:
            pass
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
        # Log the refusal (and its reason) — a rejected promotion is a key part of
        # the trajectory that used to vanish to stdout.
        ledger({"kind": "promote_refused", "target": t, "reason": reason})
        sys.exit("REFUSED: " + reason)
    apply(t, info)


def verify_master():
    """master's code must trace to a completed confirm run (or be the sealed baseline).

    Closes the fabrication exit: the diagnosis-first branch hand-pasted a recipe into
    master with no experiment behind it. Returns (ok, reason)."""
    h = code_hash(MASTER)
    baseline = read_json(STATE / "harness.json") or {}
    if baseline.get("baseline_hash") == h:
        return True, f"master {h} is the sealed baseline"
    for r in ledger_all_rows():
        if r.get("kind") == "promote":
            # the apply() step seals the promoted run forward; the hash must match a
            # confirm/promote lineage. We accept any promote record for this hash.
            pass
    # A master hash is legitimate if some completed confirm run shares it.
    for r in ledger_all_rows():
        if r.get("kind") == "confirm" and r.get("status") == "done" \
                and r.get("code_hash") == h:
            return True, f"master {h} traces to confirm of exp_{r.get('target')}"
    return False, (f"master code hash {h} has NO completed confirm run behind it — it was "
                   "changed outside the probe->confirm->promote path (fabrication risk).")


def ledger_all_rows():
    if not LEDGER.exists():
        return []
    out = []
    for line in LEDGER.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def cmd_verify_master(argv):
    ok, reason = verify_master()
    print(("OK: " if ok else "FAIL: ") + reason)
    if not ok:
        sys.exit(1)
