"""Training tools and lab commands: Job/run_jobs, probe/confirm helpers,
and every cmd_* subcommand wired into COMMANDS."""

import argparse, json, os, re, shutil, signal, statistics, subprocess, sys, time
from pathlib import Path

import promote
from utils import *


# ============================== Job / run_jobs ==============================
class Job:
    def __init__(self, name, code_dir, out_dir, env, kill_ref=None,
                 target=None, seed=None):
        self.name, self.code_dir, self.out, self.env = name, Path(code_dir), Path(out_dir), env
        self.kill_ref = kill_ref
        self.target = target
        self.seed = seed
        self.proc, self.rc, self.killed, self.logf = None, None, False, None
        self.t0, self.dur = None, None

    def launch(self, gpus):
        restore_owned(self.code_dir)
        if self.out.exists():
            shutil.rmtree(self.out)
        self.out.mkdir(parents=True)
        (self.out / "CODE_HASH").write_text(code_hash(self.code_dir))
        n = len(gpus.split(","))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, PYTHONUNBUFFERED="1",
                   OMP_NUM_THREADS="2", HARNESS_OUT=str(self.out), **self.env)
        cmd = ([sys.executable, "-m", "torch.distributed.run", "--standalone",
                f"--nproc_per_node={n}", "train.py"] if n > 1
               else [sys.executable, "train.py"])
        self.logf = open(self.out / "train.log", "w")
        self.t0 = time.time()
        self.proc = subprocess.Popen(cmd, cwd=self.code_dir, env=env, stdout=self.logf,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        print(f"  started {self.name} on GPU {gpus}", flush=True)

    def finish(self):
        self.rc = self.proc.returncode
        self.dur = time.time() - self.t0
        self.logf.close()
        seal_test(self.out)

    def kill(self, why):
        if self.proc and self.proc.poll() is None:
            kill_tree(self.proc.pid)
            self.proc.wait()
        self.killed = True
        self.rc = self.proc.returncode if self.proc else None
        if self.t0:
            self.dur = time.time() - self.t0
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "KILLED").write_text(why)
        if self.logf and not self.logf.closed:
            self.logf.close()
        seal_test(self.out)

    def losing(self):
        if not self.kill_ref:
            return None
        curve = (read_json(self.out / "metrics.json") or {}).get("curve_val_acc", [])
        n = len(curve)
        if n < KILL_FROM_EPOCH or n > len(self.kill_ref):
            return None
        gaps = [self.kill_ref[i] - curve[i] for i in range(n - KILL_PATIENCE, n)]
        if all(g > KILL_MARGIN for g in gaps):
            return (f"epochs {n - KILL_PATIENCE + 1}-{n} were "
                    + ", ".join(f"-{g:.1f}" for g in gaps) + " pts vs master")
        return None

 

def run_jobs(jobs):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("interrupted"))
    STATE.mkdir(parents=True, exist_ok=True)
    GPU_BUSY.write_text(str(os.getpid()))
    t0 = time.time()
    current = None
    try:
        with gpus_free():
            try:
                for i, j in enumerate(jobs):
                    if time.time() - t0 > JOB_LIMIT_S:
                        print(f"  time limit reached, not started: "
                              f"{', '.join(x.name for x in jobs[i:])}", flush=True)
                        break
                    current = j
                    GPU_BUSY_JSON.write_text(json.dumps({
                        "pid": os.getpid(), "name": j.name,
                        "target": j.target, "seed": j.seed,
                        "gpus": TRAIN_GPUS, "started": time.time(),
                    }))
                    j.launch(TRAIN_GPUS)
                    while True:
                        time.sleep(10)
                        if j.proc.poll() is not None:
                            j.finish()
                            print(f"  finished {j.name}: exit {j.rc} ({j.dur / 60:.1f} min)",
                                  flush=True)
                            if j.rc != 0:
                                tail_log(j.out)
                            break
                        why = j.losing()
                        if why:
                            j.kill(why)
                            print(f"  killed {j.name} early: {why}", flush=True)
                            break
                        if time.time() - t0 > JOB_LIMIT_S:
                            j.kill("time limit")
                            print(f"  time limit reached, {j.name} stopped", flush=True)
                            break
                    current = None
            finally:
                if current is not None and current.rc is None and not current.killed:
                    current.kill("interrupted")
    finally:
        GPU_BUSY.unlink(missing_ok=True)
        GPU_BUSY_JSON.unlink(missing_ok=True)
    with open(STATE / "train_times.jsonl", "a") as f:
        for j in jobs:
            if j.dur is not None:
                f.write(json.dumps({"dur": round(j.dur, 1), "job": j.name,
                                    "gpus": TRAIN_GPUS, "rc": j.rc, "killed": j.killed}) + "\n")
    return jobs

# ============================== probe helpers ==============================
def probe_env(frm, epochs, seed, overrides):
    env = {"HARNESS_SEED": str(seed), "HARNESS_STOP_EPOCH": str(frm + epochs)}
    if frm:
        env["HARNESS_RESUME"] = str(MASTER / "run" / f"ckpt_ep{frm}.pt")
    if overrides:
        env["HARNESS_SET"] = json.dumps(overrides)
    return env


def control_job(frm, epochs, seed):
    out = ROOT / "controls" / f"{code_hash(MASTER)}_f{frm}_e{epochs}_s{seed}"
    m = read_json(out / "metrics.json")
    if m and m.get("epochs_done") == frm + epochs and not (out / "KILLED").exists():
        return out, None
    return out, Job(f"control (master, seed {seed})", MASTER, out,
                    probe_env(frm, epochs, seed, {}))


def compare(ctrl_out, cand_out):
    a, b = read_json(Path(ctrl_out) / "metrics.json"), read_json(Path(cand_out) / "metrics.json")
    if not a or not b:
        return None
    n = min(len(a["curve_val_acc"]), len(b["curve_val_acc"]))
    gap = lambda m, i: m["curve_train_clean_acc"][i] - m["curve_val_acc"][i]
    return [{"epoch": a["start_epoch"] + i + 1,
             "d_val_acc": round(b["curve_val_acc"][i] - a["curve_val_acc"][i], 2),
             "d_val_loss": round(b["curve_val_loss"][i] - a["curve_val_loss"][i], 4),
             "d_clean_train_loss": round(b["curve_train_clean_loss"][i]
                                         - a["curve_train_clean_loss"][i], 4),
             "d_gap": round(gap(b, i) - gap(a, i), 2)} for i in range(n)]


def last3(rows, key="d_val_acc"):
    xs = [r[key] for r in rows[-3:]]
    return round(sum(xs) / len(xs), 2)


def verdict(delta, floor, dgap=None):
    if floor is None:
        v = "no noise floor yet"
    elif abs(delta) <= floor:
        v = f"within noise (floor ±{floor})"
    else:
        v = ("better" if delta > 0 else "worse") + f" beyond noise (floor ±{floor})"
    if dgap is not None and delta > 0 and dgap > GAP_TOL:
        v += f"; gap widened {dgap:+.2f} > {GAP_TOL}: a fit gain, not generalisation"
    return v


def print_rows(rows):
    print("  epoch  Δval_acc  Δval_loss  Δclean_train_loss  Δgap(pts)")
    for r in rows:
        print(f"  {r['epoch']:5d}  {r['d_val_acc']:+8.2f}  {r['d_val_loss']:+9.4f}  "
              f"{r['d_clean_train_loss']:+17.4f}  {r['d_gap']:+9.2f}")


# ============================== cmd_probe ==============================
def cmd_probe(argv):
    ap = argparse.ArgumentParser(prog="probe")
    ap.add_argument("target")
    ap.add_argument("--why", required=True)
    ap.add_argument("--predict", required=True)
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--belief", default=None,
                    help="belief.py id (B#) this probe tests; must be registered BEFORE the probe")
    ap.add_argument("--from", dest="frm", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--set", default="{}")
    a = ap.parse_args(argv)

    seeds = [a.seed] if a.seed is not None else [int(s) for s in a.seeds.split(",")]

    errors, overrides = [], {}
    # No tuning experiment without a registered hypothesis that explains a
    # measurement: the --hyp id must exist, and any --belief id must be
    # registered in beliefs.json (belief.py new) before the probe runs.
    hs = read_json(HYP) or []
    hyp_rec = next((h for h in hs if h.get("id") == a.hyp), None)
    if hyp_rec is None:
        errors.append(f"--hyp {a.hyp} is not registered (lab hyp new \"claim\" --from F# first; "
                      "the hypothesis must be grounded in a measured finding)")
    elif not hyp_rec.get("findings"):
        print(f"  NOTE: {a.hyp} is ungrounded (no finding cited). A grounded hypothesis "
              "names the measurement it attacks — see `lab finding`.", flush=True)
    if a.belief:
        bs = read_json(BELIEFS) or []
        if not any(b.get("id") == a.belief for b in bs):
            errors.append(f"--belief {a.belief} is not registered "
                          "(python3 belief.py new ... before the probe)")
    if "," in a.target:
        errors.append("one idea per probe: give a single target (master or N)")
    if a.frm not in (0,) + BRANCH_EPOCHS:
        errors.append(f"--from must be one of {(0,) + BRANCH_EPOCHS}")
    if not 1 <= a.epochs <= MAX_PROBE_EPOCHS:
        errors.append(f"--epochs must be 1..{MAX_PROBE_EPOCHS} (use confirm for full runs)")
    if a.frm + a.epochs > EPOCHS:
        errors.append(f"--from + --epochs must be <= {EPOCHS}")
    if a.frm and not (MASTER / "run" / f"ckpt_ep{a.frm}.pt").exists():
        errors.append(f"master has no ckpt_ep{a.frm}.pt")
    try:
        overrides = json.loads(a.set)
        assert isinstance(overrides, dict)
    except Exception:
        errors.append("--set must be a JSON object")
        overrides = {}
    master_fz = frozen_values(MASTER / "config.py")
    fz_effective = (FROZEN | set(master_fz)) - unfrozen_knobs()
    errors += [f"--set may not change frozen {k} "
               f"(request it: lab propose-unfreeze {k} --why ...)"
               for k in overrides if k in fz_effective]
    t = a.target
    if not errors:
        d = code_dir_of(t)
        if not d.exists():
            errors.append(f"{d.name} missing (run: new {t})")
        else:
            errors += [f"{d.name}: {v}" for v in precheck(d)]
            if not errors and code_hash(d) == code_hash(MASTER) and not overrides:
                errors.append(f"{d.name} is identical to master and there is no --set: nothing to test")
    if errors:
        ledger({"kind": "precheck_failed", "cmd": "probe", "target": t, "errors": errors})
        print("PRECHECK FAILED:\n" + "\n".join("  - " + e for e in errors) + "\nNothing was run.")
        sys.exit(1)

    pid = time.strftime("%m%d-%H%M%S")
    probe_dir = ROOT / "probes" / pid
    probe_dir.mkdir(parents=True, exist_ok=True)
    diff = code_diff(code_dir_of(t))
    (probe_dir / "code.diff").write_text(diff)

    name = "master" if t == "master" else f"exp_{t}"
    jobs_to_run, ctrl_cached, cand_jobs = [], {}, []
    for s in seeds:
        ctrl_out, ctrl_job = control_job(a.frm, a.epochs, s)
        ctrl_cached[s] = (ctrl_out, ctrl_job)
        if ctrl_job:
            jobs_to_run.append(ctrl_job)
        cand_out = probe_dir / f"{name}_s{s}"
        cand = Job(name, code_dir_of(t), cand_out, probe_env(a.frm, a.epochs, s, overrides), target=str(t), seed=s)
        cand_jobs.append((s, cand))
        jobs_to_run.append(cand)

    rec = {"id": pid, "hyp": a.hyp, "belief": a.belief, "target": t, "why": a.why,
           "predict": a.predict, "from": a.frm, "epochs": a.epochs, "seeds": seeds,
           "set": overrides, "code_hash": code_hash(code_dir_of(t)),
           "diff_lines": len(diff.splitlines()), "out": str(probe_dir.relative_to(ROOT))}
    ledger({"kind": "probe_started", **rec})

    print(f"PRECHECK OK. probe {pid}: branch epoch {a.frm}, {a.epochs} epochs, seeds {seeds}, "
      f"GPUs {TRAIN_GPUS}, control "
      f"{'cached' if all(v[1] is None for v in ctrl_cached.values()) else 'runs first'}",
      flush=True)
    run_jobs(jobs_to_run)

    floor = noise_floor()
    pred = predicted_value(a.predict)
    rec["kind"] = "probe"

    all_rows, deltas = [], []
    for s, cand in cand_jobs:
        ctrl_out, _ = ctrl_cached[s]
        if cand.rc != 0:
            record_crash(f"probe {pid} seed {s}", cand.out, target=t, seed=s)
            continue
        rows = compare(ctrl_out, cand.out)
        if not rows:
            continue
        print(f"\n== {cand.name} seed {s} vs control ==")
        print_rows(rows)
        all_rows.append((s, rows))
        deltas.append(last3(rows))

    if not all_rows:
        print("no result (crash, or the control failed)")
        ledger({**rec, "status": "crashed"})
        return

    k = len(deltas)
    d_mean = statistics.mean(deltas)
    per_seed = ", ".join(f"{x:+.2f}" for x in deltas)
    dgap_mean = statistics.mean(last3(rows, "d_gap") for _, rows in all_rows)
    floor_k = None if floor is None else round(floor / k ** 0.5, 2)
    v = verdict(d_mean, floor_k, dgap_mean)
    sign_ok = None if pred is None else (pred > 0) == (d_mean > 0)
    # v2 noise rejection: an 80% CI over the per-seed deltas (observed spread when
    # k>=2, else the noise floor as a 2-sigma proxy). A result whose CI straddles 0
    # is noise, however suggestive the mean — do not reason from it.
    mean_d, ci_lo, ci_hi, significant = delta_ci(deltas, floor)
    ci_str = (f"CI80 [{ci_lo:+.2f}, {ci_hi:+.2f}] "
              f"{'EXCLUDES 0 (signal)' if significant else 'straddles 0 (noise)'}"
              if ci_lo is not None else "CI80 n/a (1 seed, no floor)")
    print(f"\n== summary over {k} seed(s): Δval_acc {d_mean:+.2f} "
          f"(per seed: {per_seed}), Δgap {dgap_mean:+.2f} (limit +{GAP_TOL}) -> {v}; "
          f"{ci_str}; you predicted {a.predict}"
          + ("" if sign_ok is None else f" (direction {'right' if sign_ok else 'WRONG'})"))
    if not significant and k < 2:
        print("  NOTE: one seed cannot separate signal from noise. Add --seeds 0,1 "
              "before you trust this.")
    ledger({**rec, "status": "ok",
            "d_val_acc_last3": round(d_mean, 2), "d_val_acc_seeds": deltas,
            "d_gap_last3": round(dgap_mean, 2), "gap_ok": dgap_mean <= GAP_TOL,
            "ci80": [ci_lo, ci_hi], "significant": significant,
            "verdict": v, "direction_right": sign_ok})


# ============================== noise ==============================
def measure_noise(frm=20, epochs=5, n_seeds=NOISE_SEEDS):
    print(f"Measuring the paired probe noise floor (branch {frm}, {epochs} epochs, "
          f"seeds 1..{n_seeds} vs control seed 0)...")
    ctrl_out, ctrl_job = control_job(frm, epochs, 0)
    nulls = [Job(f"null seed {s}", MASTER, ROOT / "noise" / f"f{frm}_e{epochs}_s{s}",
                 probe_env(frm, epochs, s, {})) for s in range(1, n_seeds + 1)]
    run_jobs(([ctrl_job] if ctrl_job else []) + nulls)
    samples = []
    for j in nulls:
        if j.rc != 0:
            continue
        rows = compare(ctrl_out, j.out)
        if rows:
            samples.append(last3(rows))
    if len(samples) < 3:
        print(f"noise measurement failed or too few samples (need >= 3): {samples}")
        return
    ns = len(samples)
    rms = (sum(x * x for x in samples) / ns) ** 0.5
    sigma_hi = rms * SIGMA_UB80.get(ns, 1.2)
    floor = max(2 * sigma_hi, 0.15)
    n = read_json(NOISE_FILE) or {}
    n.update({"from": frm, "epochs": epochs, "probe_samples": samples, "n_samples": ns,
              "paired_rms": round(rms, 3), "floor": round(floor, 2),
              "note": "paired delta vs control seed 0; floor = max(2 * rms * SIGMA_UB80[n], 0.15), "
                      "for ONE seed (a k-seed mean is compared with floor/sqrt(k))"})
    NOISE_FILE.write_text(json.dumps(n, indent=1))
    print(f"noise floor: ±{floor:.2f} pts (rms {rms:.2f} over {ns} samples, "
          f"x{SIGMA_UB80.get(ns, 1.2)} upper bound; samples {samples})")


def cmd_noise(argv):
    ap = argparse.ArgumentParser(prog="noise")
    ap.add_argument("--from", dest="frm", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=NOISE_SEEDS)
    a = ap.parse_args(argv)
    measure_noise(a.frm, a.epochs, a.seeds)


# ============================== confirm ==============================
def hyp_fallback(target):
    for r in reversed(ledger_tail(100)):
        if r.get("kind") == "probe" and str(r.get("target")) == str(target):
            return r.get("hyp", "")
    return ""


def grey_zone(rec, thr):
    d, dg = rec.get("delta"), rec.get("d_gap")
    if rec.get("status") != "done" or d is None:
        return False
    if dg is not None and dg > GAP_TOL:
        return False
    return 0 < d < thr


def paired_delta(t, s):
    """EWMA(candidate seed s) - EWMA(matched master seed s), or None if unpairable.
    The paired quantity the election is built on (cancels shared seed variance)."""
    cand = read_json(code_dir_of(t) / "runs" / f"full_s{s}" / "metrics.json")
    mr = read_json(master_run_for_seed(s) / "metrics.json")
    if not cand or not mr:
        return None
    ce = tail_ewma(cand.get("curve_val_acc") or []) or cand.get("final_val_acc")
    me = tail_ewma(mr.get("curve_val_acc") or []) or mr.get("final_val_acc")
    if ce is None or me is None:
        return None
    return round(ce - me, 3)


def confirm_run(t, s, a, master_m):
    mf, mgap = master_m.get("final_val_acc"), tail_gap(master_m)
    j = Job(f"exp_{t} seed {s}", code_dir_of(t), code_dir_of(t) / "runs" / f"full_s{s}",
            {"HARNESS_SEED": str(s)},
            kill_ref=master_m.get("curve_val_acc"),
            target=str(t), seed=s)
    run_jobs([j])
    m = read_json(j.out / "metrics.json") or {}
    status = "killed" if j.killed else (
        "done" if m.get("epochs_done") == EPOCHS and j.rc == 0 else "crashed")
    g = tail_gap(m)
    rec = {"kind": "confirm", "hyp": a.hyp, "target": t, "seed": s, "why": a.why,
           "predict": a.predict, "status": status, "code_hash": code_hash(code_dir_of(t)),
           "out": str(j.out.relative_to(ROOT)),
           "final_val_acc": m.get("final_val_acc"), "val_acc": m.get("val_acc"),
           "master_final_val_acc": mf,
           "gap": None if g is None else round(g, 2),
           "master_gap": None if mgap is None else round(mgap, 2)}
    if status == "done" and mf is not None:
        rec["delta"] = round(m["final_val_acc"] - mf, 2)
        if g is not None and mgap is not None:
            rec["d_gap"] = round(g - mgap, 2)
    ledger(rec)
    if status == "crashed":
        record_crash(f"confirm exp_{t} seed {s}", j.out, target=t, seed=s)
    print(f"exp_{t} seed {s}: {status}; final_val_acc {m.get('final_val_acc')} "
          f"(master {mf}, Δ {rec.get('delta')}); best {m.get('val_acc')} @ep{m.get('best_epoch')}; "
          f"gap {rec['gap']} (master {rec['master_gap']}, Δgap {rec.get('d_gap')})")
    return rec


def cmd_confirm(argv):
    ap = argparse.ArgumentParser(prog="confirm")
    ap.add_argument("targets")
    ap.add_argument("--why", default="")
    ap.add_argument("--predict", default="")
    ap.add_argument("--hyp", default="")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", default="auto")
    a = ap.parse_args(argv)
    if a.seed is not None:
        if a.seeds != "auto":
            ap.error("give --seed or --seeds, not both")
        a.seeds = str(a.seed)
    auto = a.seeds == "auto"
    seeds = [0, 1] if auto else [int(s) for s in a.seeds.split(",")]
    targets = a.targets.split(",")
    if not a.hyp:
        a.hyp = hyp_fallback(targets[0])
    errors = []
    if auto and len(targets) > 1:
        errors.append("--seeds auto takes a single target; list seeds explicitly for several")
    for t in targets:
        if t == "master":
            errors.append("confirm an exp_N, not master")
            continue
        d = code_dir_of(t)
        if not d.exists():
            errors.append(f"{d.name} missing")
            continue
        errors += [f"{d.name}: {v}" for v in precheck(d)]
        if code_hash(d) == code_hash(MASTER):
            errors.append(f"{d.name} is identical to master (put --set values into its config.py)")
    if errors:
        ledger({"kind": "precheck_failed", "cmd": "confirm", "target": a.targets, "errors": errors})
        print("PRECHECK FAILED:\n" + "\n".join("  - " + e for e in errors) + "\nNothing was run.")
        sys.exit(1)

    master_m = read_json(MASTER / "run" / "metrics.json") or {}
    print(f"PRECHECK OK. {len(seeds)} seed(s) on GPUs {TRAIN_GPUS}; "
      f"early kill if {KILL_PATIENCE} epochs below master by > {KILL_MARGIN}…",
      flush=True)
    if auto:
        # Sequential, paired early-stop (SPRT-like): run seed 0; add seeds only while
        # the paired known-sigma decision is still undecided. Spends compute only when
        # the outcome is uncertain. Cap at 3 seeds.
        t = targets[0]
        sigma, thr = noise_sigma(full=True), full_run_threshold()
        # Only seeds with a matched master full run can be PAIRED (master/run=s0,
        # noise/full_s{k}). Don't train a seed we can't pair — it would just waste a
        # ~22-min run. Typically that's seeds 0 and 1.
        cand_seeds = [s for s in range(4) if (master_run_for_seed(s) / "metrics.json").exists()]
        if len(cand_seeds) < 2:
            print(f"  only {cand_seeds} have a matched master run; a paired election needs >=2. "
                  f"Running those; add master seeds via the baseline/noise step for more.")
        deltas = []
        for s in cand_seeds:
            rec = confirm_run(t, s, a, master_m)
            if rec["status"] != "done":
                print("  run did not finish; stopping sequential election.")
                break
            d = paired_delta(t, s)
            if d is None:
                print(f"  seed {s} could not be paired; skipping.")
                continue
            deltas.append(d)
            if s == 0 and d <= 0:
                print(f"  seed 0 paired Δ {d:+.2f} ≤ 0 — a loser; no more seeds.")
                break
            if len(deltas) >= 2:
                _, lo, hi, sig = delta_ci(deltas, thr, sigma)
                if sig and min(deltas) > 0:
                    print(f"  decisive WIN after {len(deltas)} seeds "
                          f"(paired {deltas}, 80% CI [{lo}, {hi}] excludes 0).")
                    break
                if hi is not None and hi <= 0:
                    print(f"  decisive non-win after {len(deltas)} seeds "
                          f"(CI [{lo}, {hi}]).")
                    break
                print(f"  borderline after {len(deltas)} seeds "
                      f"(CI [{lo}, {hi}]); running another seed.")
    else:
        for t in targets:
            for s in seeds:
                confirm_run(t, s, a, master_m)
    print(promote.promotion_rule())


# ============================== analyze / summary / status / new / smoke / hyp ==============================
def cmd_analyze(argv):
    ap = argparse.ArgumentParser(prog="analyze")
    ap.add_argument("target", nargs="?", default="master")
    ap.add_argument("--ckpt", default="state.pt")
    ap.add_argument("--images", type=int, default=5000)
    a = ap.parse_args(argv)
    if a.target == "master":
        run, code = MASTER / "run", MASTER
    elif re.fullmatch(r"\d+", a.target):
        code = ROOT / f"exp_{a.target}"
        runs = sorted((code / "runs").glob("*"), key=lambda p: p.stat().st_mtime)
        if not runs:
            sys.exit(f"exp_{a.target} has no full run; pass a run dir instead")
        run = runs[-1]
    else:
        run = Path(a.target)
        run = run if run.is_absolute() else ROOT / run
        m = read_json(run / "metrics.json") or {}
        code = Path(m.get("code_dir", MASTER))
        if not code.exists():
            print(f"(code folder {code} is gone; using master's code)")
            code = MASTER
    if not (run / a.ckpt).exists():
        sys.exit(f"{run / a.ckpt} not found")
    restore_owned(code)
    p = subprocess.run([sys.executable, "analyze.py", str(run), "--ckpt", a.ckpt,
                        "--images", str(a.images)],
                       cwd=code, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                       capture_output=True, text=True, timeout=1800)
    if p.returncode != 0:
        print(p.stderr[-3000:])
        sys.exit("analyze failed")
    out = STATE / "analysis" / (re.sub(r"[^\w.-]", "_",
                                       str(run.relative_to(ROOT) if run.is_relative_to(ROOT)
                                           else run.name) + ".json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(p.stdout)
    print(p.stdout)
    print(f"(saved to {out})")


def summarize(rec):
    k = rec.get("kind")
    if k == "probe":
        return (f"probe {rec.get('id')} {rec.get('target')} {json.dumps(rec.get('set') or {})} "
                f"from {rec.get('from')}+{rec.get('epochs')}: Δ {rec.get('d_val_acc_last3')} "
                f"Δgap {rec.get('d_gap_last3')} [{rec.get('verdict', rec.get('status'))}] "
                f"predicted {rec.get('predict')} | {rec.get('why', '')[:80]}")
    if k == "confirm":
        return (f"confirm exp_{rec.get('target')} seed {rec.get('seed')}: {rec.get('status')} "
                f"final {rec.get('final_val_acc')} Δ {rec.get('delta')} Δgap {rec.get('d_gap')} "
                f"| {rec.get('why', '')[:80]}")
    if k == "promote":
        return (f"PROMOTE exp_{rec.get('target')} gain {rec.get('gain')} Δgap {rec.get('d_gap')} "
                f"-> master {rec.get('new_master_final_val_acc')}")
    if k == "reset":
        return f"RESET: {rec.get('why')} (numbers above this line are not comparable)"
    if k == "new":
        w = rec.get("why", "")
        return f"new exp_{rec.get('target')} code {rec.get('code_hash')}" + (f" | {w[:80]}" if w else "")
    if k == "belief_new":
        return (f"belief {rec.get('id')} REGISTERED (before result): "
                f"{rec.get('claim', '')[:80]} [{rec.get('criterion')}] "
                f"priors {rec.get('prior')}")
    if k == "belief_test":
        return (f"belief {rec.get('id')} seed {rec.get('seed')}: {rec.get('value')} "
                f"{'PASS' if rec.get('pass') else 'fail'} -> {rec.get('status')} "
                f"(posterior {rec.get('posterior')}) {rec.get('code_version', '')}")
    if k == "analysis":
        body = {kk: vv for kk, vv in rec.items()
                if kk not in ("kind", "script", "ts", "out")}
        return f"analysis {rec.get('script')}: {json.dumps(body)[:140]} -> {rec.get('out', '')}"
    if k == "frontier":
        pk = rec.get("peak") or {}
        return (f"frontier: {rec.get('n_cells')} cells, peak {pk.get('tag')} "
                f"val {pk.get('val_acc')} train_clean {pk.get('train_clean_acc')} "
                f"| front {rec.get('front')}")
    return json.dumps(rec)[:160]


def unprobed_exps():
    """FIX 3 — exp_N dirs that differ from master and have no probe in the ledger."""
    probes = set()
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            try:
                r = json.loads(line)
                if r.get("kind") == "probe" and r.get("target") and str(r["target"]) != "master":
                    probes.add(str(r["target"]))
            except Exception:
                pass
    unprobed = []
    for d in sorted(ROOT.glob("exp_*")):
        try:
            n = d.name.split("_", 1)[1]
        except IndexError:
            continue
        if n in probes:
            continue
        if code_hash(d) == code_hash(MASTER):
            continue
        unprobed.append(f"exp_{n}")
    return unprobed

def full_run_minutes():
    tt = STATE / "train_times.jsonl"
    if tt.exists():
        for line in reversed(tt.read_text().splitlines()):
            try:
                r = json.loads(line)
                if r.get("job", "").startswith("exp_") and not r.get("killed"):
                    return r["dur"] / 60
            except Exception:
                pass
    return 22.0 if len(TRAIN_GPUS.split(",")) >= 2 else 45.0

def cmd_status(argv):
    m = read_json(MASTER / "run" / "metrics.json") or {}
    n = read_json(NOISE_FILE) or {}
    dl = (read_json(STATE / "deadline.json") or {}).get("deadline")
    g = tail_gap(m)
    print(f"master: final_val_acc {m.get('final_val_acc')} | best {m.get('val_acc')} "
          f"@ep{m.get('best_epoch')} | train-val gap {'n/a' if g is None else f'{g:.2f}'} pts "
          f"(last 3 ep) | code {code_hash(MASTER)}")
    # FIX 2 — absolute paths so the agent stops guessing relative locations.
    print(f"state: {STATE} | ledger: {LEDGER} | hypotheses: {HYP} | beliefs: {BELIEFS}")
    print(f"noise: probe floor ±{n.get('floor')} pts (branch {n.get('from')}, {n.get('epochs')} epochs, "
          f"paired rms {n.get('paired_rms')} over {n.get('n_samples')}); "
          f"full-run seed Δ {n.get('full_run_seed_delta')}; "
          f"promotion threshold {full_run_threshold()}; gap may widen at most +{GAP_TOL}")
    if dl:
        print(f"time left: {(dl - time.time()) / 3600:.2f} h")
    print(f"expected: probe ~2 min, full run ~{full_run_minutes():.1f} min, "
          f"confirm same per seed (second seed only if needed) (GPUs {TRAIN_GPUS})")
    tt = STATE / "train_times.jsonl"
    if tt.exists():
        recent = []
        for line in tt.read_text().splitlines()[-6:]:
            try:
                r = json.loads(line)
                if "job" in r:
                    recent.append(f"{r['job']} {r['dur'] / 60:.1f} min")
            except Exception:
                pass
        if recent:
            print("recent job durations: " + "; ".join(recent))
    hs = read_json(HYP) or []
    if hs:
        open_n = sum(1 for h in hs if h.get("status") == "open")
        print(f"hypotheses: {len(hs)} total, {open_n} open (see: hyp new / hyp set)")
    # Pre-registered beliefs (belief.py) — the diagnostic cycle's registry.
    bs = read_json(BELIEFS) or []
    if bs:
        st = {}
        for b in bs:
            st[b.get("status", "open")] = st.get(b.get("status", "open"), 0) + 1
        print("beliefs: " + ", ".join(f"{v} {k}" for k, v in sorted(st.items()))
              + " (python3 belief.py show)")
        for b in bs:
            if b.get("status", "open") == "open":
                crit = f"[{b.get('metric', '?')} {b.get('op', '?')} {b.get('threshold')}]"
                print(f"  {b['id']}: {b.get('claim', '')[:90]} {crit}")
    # v2 — findings registry: the grounded observations a hypothesis must cite.
    fs = load_findings()
    if fs:
        print(f"findings: {len(fs)} (a hypothesis must cite one: lab hyp new \"...\" --from F#)")
        for f in fs[-6:]:
            print(f"  {f['id']}: {f.get('text', '')[:100]}")
    else:
        print("findings: none yet — `lab finding new \"...\" --source <errors.json|probe id>` "
              "before registering a hypothesis")
    # v2 — probe->full agreement: does a 5-epoch probe predict the full run? If this
    # is low, stop trusting probes as facts (the whole point of source-weighting).
    agree = tot = 0
    for b in bs:
        res = b.get("results", [])
        probe_pass = any(r.get("pass") and r.get("source", "probe") == "probe" for r in res)
        full = [r for r in res if r.get("source") in ("full", "diagnostic")]
        if probe_pass and full:
            tot += 1
            if any(r.get("pass") for r in full):
                agree += 1
    if tot:
        print(f"probe->full agreement: {agree}/{tot} probe-passing beliefs survived a full run"
              + ("  (probes are NOT predictive here — treat them as hints)" if agree * 2 < tot else ""))
    # v2 — confirmed mechanisms are the PRIMARY success metric (above promotions):
    # an ESTABLISHED belief already requires a non-probe pass under the new rule.
    mechs = [b for b in bs if b.get("status") == "ESTABLISHED"]
    allrows = ledger_all()          # read the ledger ONCE; reuse below (was read ~3x/call)
    npromote = sum(1 for r in allrows if r.get("kind") == "promote")
    print(f"confirmed mechanisms: {len(mechs)} (ESTABLISHED beliefs — the primary goal); "
          f"promotions: {npromote}")
    # v2 — unresolved crashes block a clean stop: fix the code and rerun.
    cr = unresolved_crashes()
    if cr:
        print(f"UNRESOLVED CRASHES: {len(cr)} — fix the code and rerun, or `lab crash resolve ID --why`")
        for c in cr[:3]:
            print(f"  crash {c.get('id')} [{c.get('context')}]: "
                  + (c.get("log_tail", "").splitlines() or ["(no log)"])[-1][:120])
    # v2 — harness issues: the harness can be wrong; recorded bugs await a fix.
    issues = open_harness_issues()
    if issues:
        print(f"OPEN HARNESS ISSUES: {len(issues)} (lab issue show) — recorded for the operator")
    # v2 — pending unfreeze requests await an operator decision.
    pend = [r for r in allrows if r.get("kind") == "unfreeze_request"]
    appr = unfrozen_knobs()
    pend = [r for r in pend if r.get("knob") not in appr]
    if pend:
        print(f"pending unfreeze requests: {sorted({r.get('knob') for r in pend})} (operator decision)")
    if appr:
        print(f"operator-UNFROZEN knobs (usable in --set): {sorted(appr)}")
    # v2 — the knowledge state K (the "weights"): loss = unexplained error structure,
    # the learning curve. Derive the next step with `lab next`, update with `lab know`.
    try:
        import knowledge as _K
        _k = _K.load()
        _lo = _K.loss(_k, bs)
        _top = _K.rank_next(_k)
        print(f"knowledge K: loss(unexplained) {_lo['unexplained']} | mechanisms "
              f"{_lo['n_established']}/{_lo['n_mechanisms']} established | open {_lo['n_open']} "
              f"| churn {_lo['churn']}  (lab next / lab know / lab loss)")
        if _top:
            print(f"  next (most informative): [{_top[0]['id']}] {_top[0]['question'][:90]}")
    except Exception:
        pass
    # FIX 3 — surface unprobed exps before the agent creates another one.
    unprobed = unprobed_exps()
    if unprobed:
        print(f"UNPROBED experiments (differ from master, never probed): {unprobed}")
        for x in unprobed:
            w = ROOT / x / "WHY.txt"
            if w.exists():
                print(f"  {x}: {w.read_text().strip()[:100]}")
    # Keep status compact (it used to emit ~17k chars and is read every round,
    # which bloated context): last 8 records, each line capped.
    lines = LEDGER.read_text().splitlines()[-8:] if LEDGER.exists() else []
    print("recent experiments (last 8):" if lines else "no experiments yet")
    for line in lines:
        try:
            print("  " + summarize(json.loads(line))[:160])
        except Exception:
            pass
    if NEXT.exists():
        print("NEXT.md says: " + NEXT.read_text().strip()[:160])


def cmd_summary(argv):
    m = read_json(MASTER / "run" / "metrics.json") or {}
    g = tail_gap(m)
    print(f"master: final_val_acc {m.get('final_val_acc')} best {m.get('val_acc')}"
          f"@ep{m.get('best_epoch')} gap {fmt(g)} code {code_hash(MASTER)}")
    dyn = MASTER / "run" / "dynamics.jsonl"
    if dyn.exists():
        rows = []
        for line in dyn.read_text(errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
        if rows:
            last = rows[-1]
            for k in ("ece", "dead_channels", "upd_ratio", "branch_ratio",
                      "attn_entropy", "logit_std"):
                if k in last:
                    v = last[k]
                    if isinstance(v, dict):
                        worst = sorted(((kk, vv) for kk, vv in v.items()
                                        if isinstance(vv, (int, float))),
                                       key=lambda t: abs(t[1]), reverse=True)[:8]
                        print(f"  {k}: " + ", ".join(f"{kk}={vv:.3g}" for kk, vv in worst))
                    else:
                        print(f"  {k}: {v}")
    # Measurement-framework lines (lab errors / lab curve / lab frontier).
    er = read_json(STATE / "analysis" / "errors.json")
    if er:
        tk = ((er.get("per_checkpoint") or {}).get("state.pt") or {}).get("topk") or {}
        ncm, na = er.get("ncm") or {}, er.get("noise_audit") or {}
        print(f"  errors: top1 {tk.get('1')} top3 {tk.get('3')} top5 {tk.get('5')} "
              f"top10 {tk.get('10')} | NCM {ncm.get('val_acc')} "
              f"(Δ vs head {ncm.get('delta_vs_head')}) | CKA ep20→final "
              f"{er.get('cka_ep20_vs_final')} | val ceiling ~{na.get('val_ceiling_estimate')}")
    fr = read_json(STATE / "analysis" / "frontier.json")
    if fr:
        pk = fr.get("peak") or {}
        print(f"  frontier: peak {pk.get('tag')} val {pk.get('val_acc')} "
              f"train_clean {pk.get('train_clean_acc')} (master "
              f"{(fr.get('master_ref') or {}).get('val_acc')}) | front "
              f"{fr.get('pareto_front')} | {'; '.join(fr.get('hints') or {})}")
    cv = read_json(STATE / "analysis" / "curves.json")
    if cv:
        st, da = cv.get("steps") or {}, cv.get("data") or {}
        print(f"  curves: steps asymptote {st.get('asymptote')} "
              f"budget@{cv.get('target')} {st.get('budget_for_target')} "
              f"rising@ref {st.get('rising_at_ref')} | data asymptote "
              f"{da.get('asymptote')} budget@{cv.get('target')} "
              f"{da.get('budget_for_target')}")
    if (STATE / "analysis").exists():
        for f in sorted((STATE / "analysis").glob("*.json"))[-2:]:
            print(f"-- {f.name}: {f.read_text()[:800]}")


def cmd_new(argv):
    ap = argparse.ArgumentParser(prog="new")
    ap.add_argument("n", help="experiment number")
    ap.add_argument("--why", default="", help="one-line description of what this exp tests")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"\d+", a.n):
        sys.exit("usage: new N [--why W]")
    d = ROOT / f"exp_{a.n}"
    busy = read_json(GPU_BUSY_JSON) or {}
    if busy.get("target") and str(busy["target"]) == a.n and training_active():
        sys.exit(f"exp_{a.n} is currently training; kill it first (`lab kill {a.n}`)")
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for f in EDITABLE:                               # was EDITABLE + ("CLAUDE.md",)
        shutil.copy(MASTER / f, d / f)
    # CLAUDE.md lives at ROOT; copy it into exp_N if it exists so agent cwd
    # inside exp_N still sees it
    if (ROOT / "CLAUDE.md").exists():
        shutil.copy(ROOT / "CLAUDE.md", d / "CLAUDE.md")
    restore_owned(d)
    h = code_hash(d)
    ledger({"kind": "new", "target": a.n, "code_hash": h,
            "from": code_hash(MASTER), "why": a.why})
    if a.why:
        (d / "WHY.txt").write_text(a.why + "\n")
    print(f"{d.relative_to(ROOT)} = master code {h}; "
          f"edit its config.py/model.py/engine.py/data.py")
    if a.why:
        print(f"  why: {a.why}")
    unprobed = [x for x in unprobed_exps() if x != f"exp_{a.n}"]
    if unprobed:
        print(f"  WARNING: unprobed experiments exist: {unprobed}; "
              f"consider probing them before creating a new one")


def cmd_smoke(argv):
    if not argv or not re.fullmatch(r"\d+", argv[0]):
        sys.exit("usage: smoke N")
    t = argv[0]
    d = ROOT / f"exp_{t}"
    if not d.exists():
        sys.exit(f"exp_{t} missing (run: new {t})")
    errors = precheck(d)
    if errors:
        print("PRECHECK FAILED:\n" + "\n".join("  - " + e for e in errors))
        sys.exit(1)
    out = d / "runs" / f"smoke_{int(time.time())}"
    j = Job(f"smoke exp_{t}", d, out, {"HARNESS_SEED": "0", "HARNESS_STOP_EPOCH": "2"})
    run_jobs([j])
    m = read_json(out / "metrics.json") or {}
    va = m.get("val_acc")
    ok = j.rc == 0 and va is not None and va > 3.0
    print(f"\nsmoke {'PASS' if ok else 'FAIL'}: rc={j.rc} val_acc={va} (need >3.0)")
    sys.exit(0 if ok else 1)


def load_findings():
    return read_json(FINDINGS) or []


def cmd_finding(argv):
    """v2 — register a measured observation. Findings are the only legal parent of a
    hypothesis, so a diagnosis can *generate* an experiment, not only veto a knob."""
    if not argv or argv[0] not in ("new", "show"):
        sys.exit('usage: finding new "observation" --source SRC [--metric k=v] | finding show')
    fs = load_findings()
    if argv[0] == "show":
        if not fs:
            print("no findings yet (lab finding new \"...\" --source <analysis/errors.json|probe id|dynamics>)")
        for f in fs:
            print(f"{f['id']:5} {f.get('text', '')}")
            print(f"      source: {f.get('source', '?')}"
                  + (f"   metric: {f['metric']}" if f.get('metric') else ""))
        return
    ap = argparse.ArgumentParser(prog="finding new")
    ap.add_argument("text", nargs="+")
    ap.add_argument("--source", required=True,
                    help="where it was measured: an analysis json, a probe/confirm id, "
                         "dynamics.jsonl, or `lab errors/curve/frontier`")
    ap.add_argument("--metric", default="", help="optional key=value the finding rests on")
    a = ap.parse_args(argv[1:])
    text = " ".join(a.text).strip()
    if not text:
        sys.exit("finding new requires an observation")
    n = 1
    while any(f.get("id") == f"F{n}" for f in fs):
        n += 1
    fid = f"F{n}"
    fs.append({"id": fid, "text": text, "source": a.source, "metric": a.metric,
               "created": int(time.time())})
    FINDINGS.write_text(json.dumps(fs, indent=1))
    ledger({"kind": "finding", "id": fid, "text": text, "source": a.source,
            "metric": a.metric})
    print(f"{fid} registered: {text}")
    print(f"  source: {a.source}" + (f"   metric: {a.metric}" if a.metric else ""))
    print(f"  A hypothesis may now cite it: lab hyp new \"...\" --from {fid}")


def cmd_hyp(argv):
    if not argv:
        sys.exit('usage: hyp new "claim" --from F#[,F#] | '
                 "hyp set H# --status open|confirmed|refuted|inconclusive [--ledger ID ...]")
    hs = read_json(HYP) or []
    if argv[0] == "new":
        ap = argparse.ArgumentParser(prog="hyp new")
        ap.add_argument("claim", nargs="+")
        ap.add_argument("--from", dest="frm", default="none",
                        help="finding id(s) this hypothesis is grounded in (F#[,F#]); "
                             "omitting it (or 'none') registers an UNGROUNDED hypothesis, "
                             "logged for review — a grounded one names the measurement it attacks")
        a = ap.parse_args(argv[1:])
        claim = " ".join(a.claim).strip()
        if not claim:
            sys.exit("hyp new requires a claim")
        cited = [] if a.frm.strip().lower() == "none" else \
            [x.strip() for x in a.frm.split(",") if x.strip()]
        known = {f["id"] for f in load_findings()}
        missing = [c for c in cited if c not in known]
        if missing:
            sys.exit(f"unknown finding(s) {missing}; register with `lab finding new ...` "
                     f"first (known: {sorted(known) or 'none'}). A hypothesis must be "
                     "grounded in a measurement.")
        n = 1
        while any(h.get("id") == f"H{n}" for h in hs):
            n += 1
        hid = f"H{n}"
        hs.append({"id": hid, "claim": claim, "status": "open", "ledger": [],
                   "findings": cited, "created": int(time.time())})
        HYP.write_text(json.dumps(hs, indent=1))
        if not cited:
            print(f"{hid} (UNGROUNDED — no finding cited; this is logged for review)")
        else:
            print(f"{hid} grounded in {cited}")
        ledger({"kind": "hyp_new", "id": hid, "claim": claim, "findings": cited})
        return
    if argv[0] == "set":
        ap = argparse.ArgumentParser(prog="hyp set")
        ap.add_argument("id")
        ap.add_argument("--status", required=True,
                        choices=["open", "confirmed", "refuted", "inconclusive"])
        ap.add_argument("--ledger", action="append", default=[])
        a = ap.parse_args(argv[1:])
        for h in hs:
            if h.get("id") == a.id:
                h["status"] = a.status
                h["ledger"] = list(dict.fromkeys(h.get("ledger", []) + a.ledger))
                HYP.write_text(json.dumps(hs, indent=1))
                print(f"{a.id} -> {a.status}")
                return
        sys.exit(f"{a.id} not found")
    sys.exit(f"unknown hyp subcommand: {argv[0]}")



# ============================== new commands (autohar + convenience) ==============================

def cmd_tail(argv):
    """Tail the train.log of the latest (or specified) run for a target."""
    ap = argparse.ArgumentParser(prog="tail")
    ap.add_argument("target", help="exp_N, master, or a run dir")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("-n", type=int, default=30)
    a = ap.parse_args(argv)
    if a.target == "master":
        runs = [MASTER / "run"]
    elif a.target.startswith("exp_"):
        n = a.target[4:]
        d = ROOT / f"exp_{n}" / "runs"
        runs = sorted(d.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True) if d.exists() else []
    else:
        p = Path(a.target)
        runs = [p if p.is_absolute() else ROOT / p]
    if a.seed is not None:
        runs = [r for r in runs if f"s{a.seed}" in r.name]
    for run in runs:
        log = run / "train.log"
        if log.exists():
            print(f"== {run.relative_to(ROOT) if run.is_relative_to(ROOT) else run} ==")
            print("\n".join(log.read_text(errors="replace").splitlines()[-a.n:]))
            return
    print(f"no train.log found for {a.target}")


def cmd_kill(argv):
    """Kill the running training (or a specific target)."""
    ap = argparse.ArgumentParser(prog="kill")
    ap.add_argument("target", nargs="?", default="any")
    ap.add_argument("--all", action="store_true", help="kill whatever is running")
    a = ap.parse_args(argv)
    if a.all:
        if training_active() and GPU_BUSY.exists():
            try:
                kill_tree(int(GPU_BUSY.read_text().strip()))
            except ValueError:
                pass
        GPU_BUSY.unlink(missing_ok=True)
        GPU_BUSY_JSON.unlink(missing_ok=True)
        print("killed all training")
        return
    d = read_json(GPU_BUSY_JSON)
    if not training_active() or not d:
        print("no training running")
        return
    if a.target == "any" or str(d.get("target")) == a.target or d.get("name") == a.target:
        kill_tree(d["pid"])
        GPU_BUSY.unlink(missing_ok=True)
        GPU_BUSY_JSON.unlink(missing_ok=True)
        print(f"killed {d.get('name', d.get('target'))}")
    else:
        print(f"no training for {a.target} (running: {d.get('name')})")


def cmd_wait(argv):
    """Block until the running training finishes (or timeout). Used by the autohar engine."""
    ap = argparse.ArgumentParser(prog="wait")
    ap.add_argument("target", nargs="?", default="any")
    ap.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args(argv)
    t0 = time.time()
    while time.time() - t0 < a.timeout:
        if not training_active():
            print("done")
            return
        d = read_json(GPU_BUSY_JSON) or {}
        if a.target == "any" or str(d.get("target")) == a.target:
            time.sleep(10)
        else:
            print(f"not training {a.target}")
            return
    sys.exit(f"timeout waiting for {a.target}")


def cmd_diff(argv):
    """Show the diff of exp_N (or master) vs master."""
    ap = argparse.ArgumentParser(prog="diff")
    ap.add_argument("target", help="master | exp_N | N")
    a = ap.parse_args(argv)
    t = a.target
    if t.startswith("exp_"):
        t = t[4:]
    elif re.fullmatch(r"\d+", t):
        pass
    elif t != "master":
        sys.exit("target must be master or exp_N")
    print(code_diff(code_dir_of(t)) or "(no diff)")


def cmd_compare(argv):
    """Compare the latest full run of several targets."""
    ap = argparse.ArgumentParser(prog="compare")
    ap.add_argument("runs", nargs="+", help="exp_N, master (or 'master' for the baseline)")
    a = ap.parse_args(argv)
    rows = []
    for spec in a.runs:
        spec = spec.strip()
        if spec == "master":
            m = read_json(MASTER / "run" / "metrics.json")
            if m:
                rows.append(("master", m))
            continue
        n = spec[4:] if spec.startswith("exp_") else spec
        d = code_dir_of(n)
        runs = sorted((d / "runs").glob("*"), key=lambda p: p.stat().st_mtime, reverse=True) if d.exists() else []
        if runs:
            m = read_json(runs[0] / "metrics.json")
            if m:
                rows.append((f"exp_{n}", m))
    if not rows:
        print("no finished runs found")
        return
    print(f"{'target':16} {'final':>8} {'best@ep':>12} {'gap':>8}")
    for name, m in rows:
        gap = tail_gap(m)
        print(f"{name:16} {m.get('final_val_acc', 0):8.2f} "
              f"{m.get('val_acc', 0):6.2f}@{m.get('best_epoch', 0):<4} "
              f"{gap if gap is None else round(gap, 2):>8}")


# ============================== measurement frameworks ==============================
# `lab errors` / `lab curve` / `lab frontier` decompose "why not 90%" into
# representation/data x budget x knobs, in that order (3 -> 1 -> 2: cheapest
# and most decisive first). The canonical scripts live in src/analysis/
# (harness-owned, seeded into Runtime/lab/analysis/ at session start by
# ensure_analysis_scripts); these commands own the GPU runs and the JSON.

def _analysis_script(name):
    p = ROOT / "analysis" / f"{name}.py"
    if not p.exists():
        sys.exit(f"analysis/{name}.py missing — the harness seeds src/analysis/ at "
                 f"session start; check ensure_analysis_scripts()")
    return p


def _cpu_env():
    return dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1",
                OMP_NUM_THREADS="2")


def cmd_errors(argv):
    """Framework 3 — error structure + data ceiling (CPU, ~5-10 min)."""
    ap = argparse.ArgumentParser(prog="errors")
    ap.add_argument("--run", default=None, help="run dir with checkpoints (default master/run)")
    ap.add_argument("--images", type=int, default=5000, help="val images to analyse")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    run = Path(a.run) if a.run else MASTER / "run"
    out = Path(a.out) if a.out else STATE / "analysis" / "errors.json"
    script = _analysis_script("errors")
    print(f"lab errors: {run} ({a.images} val images, CPU) -> {out}", flush=True)
    p = subprocess.run([sys.executable, str(script), "--run", str(run),
                        "--code", str(MASTER), "--images", str(a.images),
                        "--out", str(out)],
                       cwd=str(MASTER), env=_cpu_env(), timeout=7200)
    if p.returncode != 0:
        sys.exit("errors analysis failed (see output above)")
    er = read_json(out) or {}
    tk = ((er.get("per_checkpoint") or {}).get("state.pt") or {}).get("topk") or {}
    ncm, na, sc = er.get("ncm") or {}, er.get("noise_audit") or {}, er.get("superclass") or {}
    ledger({"kind": "analysis", "script": "errors", "out": str(out), "topk": tk,
            "ncm_val_acc": ncm.get("val_acc"), "ncm_delta_vs_head": ncm.get("delta_vs_head"),
            "cka_ep20_vs_final": er.get("cka_ep20_vs_final"),
            "val_ceiling_estimate": na.get("val_ceiling_estimate"),
            "superclass_coverage": sc.get("coverage"),
            "within_superclass_error_frac": sc.get("within_superclass_error_frac")})
    print(f"errors: top1 {tk.get('1')} top3 {tk.get('3')} top5 {tk.get('5')} top10 {tk.get('10')} | "
          f"NCM {ncm.get('val_acc')} (Δ vs head {ncm.get('delta_vs_head')}) | "
          f"CKA ep20→final {er.get('cka_ep20_vs_final')} | "
          f"val ceiling est {na.get('val_ceiling_estimate')} | "
          f"superclasses: {sc.get('coverage')}, within-superclass err frac "
          f"{sc.get('within_superclass_error_frac')}")
    for k, v in (er.get("hints") or {}).items():
        print(f"  {k}: {v}")


def cmd_curve(argv):
    """Framework 1 — learning-curve scaling (GPU: short runs + data subsamples)."""
    ap = argparse.ArgumentParser(prog="curve")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--fracs", default="0.25,0.5",
                    help="train-set subsample fractions (HARNESS_DATA_FRAC; empty = skip)")
    ap.add_argument("--short", default="10,20",
                    help="short from-scratch runs, epochs (empty = skip; the master's own "
                         "40-ep curve already anchors ep1-40 for free)")
    ap.add_argument("--target", type=float, default=90.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    fracs = [float(f) for f in a.fracs.split(",") if f.strip()]
    shorts = [int(e) for e in a.short.split(",") if e.strip()]
    h8 = code_hash(MASTER)[:8]
    cdir = ROOT / "curve" / h8
    cdir.mkdir(parents=True, exist_ok=True)
    out = Path(a.out) if a.out else STATE / "analysis" / "curves.json"

    mm = read_json(MASTER / "run" / "metrics.json") or {}
    runs = [{"role": "master", "metrics": str(MASTER / "run" / "metrics.json"),
             "epochs": mm.get("epochs_done"), "final_val_acc": mm.get("final_val_acc")}]
    jobs = []
    for s in seeds:
        for e in shorts:
            tag, od = f"short_e{e}_s{s}", cdir / f"short_e{e}_s{s}"
            m = read_json(od / "metrics.json")
            if m and m.get("epochs_done") == e and not (od / "KILLED").exists():
                print(f"  curve {tag}: cached")
            else:
                jobs.append(Job(f"curve {tag}", MASTER, od,
                                {"HARNESS_SEED": str(s), "HARNESS_STOP_EPOCH": str(e)}))
            runs.append({"role": "short", "epochs": e, "seed": s,
                         "metrics": str(od / "metrics.json")})
        for f in fracs:
            tag = f"frac{int(round(f * 100))}_s{s}"
            od = cdir / tag
            m = read_json(od / "metrics.json")
            if m and m.get("epochs_done") == EPOCHS and not (od / "KILLED").exists():
                print(f"  curve {tag}: cached")
            else:
                jobs.append(Job(f"curve {tag}", MASTER, od,
                                {"HARNESS_SEED": str(s), "HARNESS_DATA_FRAC": str(f)}))
            runs.append({"role": "frac", "frac": f, "seed": s,
                         "metrics": str(od / "metrics.json")})
    if jobs:
        print(f"lab curve: {len(jobs)} run(s) on GPUs {TRAIN_GPUS} (short: {shorts} ep; "
              f"data fracs: {fracs}; the master 40-ep curve is free)", flush=True)
        run_jobs(jobs)
    (cdir / "manifest.json").write_text(json.dumps({"runs": runs, "target": a.target}, indent=1))

    script = _analysis_script("curves")
    p = subprocess.run([sys.executable, str(script), "--master-run", str(MASTER / "run"),
                        "--curve-dir", str(ROOT / "curve"), "--target", str(a.target),
                        "--out", str(out)],
                       cwd=str(MASTER), env=_cpu_env(), timeout=600)
    if p.returncode != 0:
        sys.exit("curves analysis failed (see output above)")
    cv = read_json(out) or {}
    keys = ("asymptote", "budget_for_target", "slope_at_ref", "rising_at_ref",
            "val_at_4x_budget", "verdict")
    ledger({"kind": "analysis", "script": "curve", "out": str(out),
            "steps": {k: (cv.get("steps") or {}).get(k) for k in keys},
            "data": {k: (cv.get("data") or {}).get(k) for k in keys}})
    for axis in ("steps", "data"):
        r = cv.get(axis) or {}
        print(f"curve[{axis}]: asymptote {r.get('asymptote')} | budget for {a.target}% "
              f"{r.get('budget_for_target')} | val@4x {r.get('val_at_4x_budget')} | "
              f"slope@ref {r.get('slope_at_ref')} | {r.get('verdict')}")


def _cfg_val(name, default):
    """Read a numeric config value from master's config.py (regex; no import)."""
    p = MASTER / "config.py"
    if p.exists():
        m = re.search(rf"^{name}\s*=\s*([0-9.eE+-]+)", p.read_text(), re.M)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
    return default


def cmd_frontier(argv):
    """Framework 2 — regularization factorial (GPU: 5-ep paired probes per cell).

    Grid: augmentation strength (scales MIXUP_ALPHA, CUTMIX_ALPHA, JITTER) x
    weight decay. Each cell is a probe from the branch point against the cached
    master control; the master cell (aug=1, wd=master) IS the control. The
    swept knobs are policy-frozen for `lab probe --set` — the frontier sets
    them via HARNESS_SET as a harness-owned MEASUREMENT, not a recipe change;
    a winning cell is promoted only through the normal probe->confirm->promote
    path (which needs the operator to unfreeze the knob first)."""
    ap = argparse.ArgumentParser(prog="frontier")
    ap.add_argument("--from", dest="frm", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--aug", default="0.25,0.5,1,2",
                    help="augmentation-strength multipliers (avoid 0: timm Mixup with "
                         "alpha=0 crashes; use a small value like 0.1 for near-no-aug)")
    ap.add_argument("--wd", default="0.01,0.1,0.5", help="weight-decay values")
    ap.add_argument("--extra", default="{}",
                    help="JSON overrides applied to every cell (e.g. LABEL_SMOOTHING, "
                         "STOCHASTIC_DEPTH, MLP_DROPOUT, ATTENTION_DROPOUT)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    augs = [float(x) for x in a.aug.split(",") if x.strip()]
    wds = [float(x) for x in a.wd.split(",") if x.strip()]
    try:
        extra = json.loads(a.extra)
        assert isinstance(extra, dict)
    except Exception:
        sys.exit("--extra must be a JSON object")
    if a.frm not in (0,) + BRANCH_EPOCHS:
        sys.exit(f"--from must be one of {(0,) + BRANCH_EPOCHS}")
    if a.frm + a.epochs > EPOCHS:
        sys.exit(f"--from + --epochs must be <= {EPOCHS}")
    if a.frm and not (MASTER / "run" / f"ckpt_ep{a.frm}.pt").exists():
        sys.exit(f"master has no ckpt_ep{a.frm}.pt")

    h8 = code_hash(MASTER)[:8]
    fdir = ROOT / "frontier" / h8
    fdir.mkdir(parents=True, exist_ok=True)
    out = Path(a.out) if a.out else STATE / "analysis" / "frontier.json"
    floor = noise_floor()
    base = {"MIXUP_ALPHA": _cfg_val("MIXUP_ALPHA", 0.8),
            "CUTMIX_ALPHA": _cfg_val("CUTMIX_ALPHA", 1.0),
            "JITTER": _cfg_val("JITTER", 0.2),
            "WEIGHT_DECAY": _cfg_val("WEIGHT_DECAY", 0.1)}

    jobs, cells = [], []
    for s in seeds:
        ctrl_out, ctrl_job = control_job(a.frm, a.epochs, s)
        if ctrl_job:
            jobs.append(ctrl_job)
        for aug in augs:
            for wd in wds:
                ov = {"MIXUP_ALPHA": round(base["MIXUP_ALPHA"] * aug, 4),
                      "CUTMIX_ALPHA": round(base["CUTMIX_ALPHA"] * aug, 4),
                      "JITTER": round(base["JITTER"] * aug, 4),
                      "WEIGHT_DECAY": wd, **extra}
                is_master = (aug == 1.0 and wd == base["WEIGHT_DECAY"] and not extra)
                tag = f"a{aug}_w{wd}_s{s}"
                if is_master:
                    print(f"  frontier {tag}: master cell = cached control")
                    metrics_dir = str(ctrl_out)
                else:
                    od = fdir / tag
                    m = read_json(od / "metrics.json")
                    if m and m.get("epochs_done") == a.frm + a.epochs \
                            and not (od / "KILLED").exists():
                        print(f"  frontier {tag}: cached")
                    else:
                        jobs.append(Job(f"frontier {tag}", MASTER, od,
                                        probe_env(a.frm, a.epochs, s, ov)))
                    metrics_dir = str(od)
                cells.append({"tag": tag, "aug": aug, "wd": wd, "set": ov, "seed": s,
                              "metrics": metrics_dir, "is_master_cell": is_master})

    if jobs:
        print(f"lab frontier: {len(jobs)} run(s) on GPUs {TRAIN_GPUS} "
              f"(branch {a.frm}, {a.epochs} ep/cell, control cached; floor ±{floor})",
              flush=True)
        run_jobs(jobs)
    (fdir / "manifest.json").write_text(json.dumps(
        {"cells": cells, "floor": floor, "from": a.frm, "epochs": a.epochs,
         "grid": {"aug": augs, "wd": wds, "extra": extra, "base": base}}, indent=1))

    script = _analysis_script("frontier")
    p = subprocess.run([sys.executable, str(script), "--frontier-dir", str(ROOT / "frontier"),
                        "--out", str(out)],
                       cwd=str(MASTER), env=_cpu_env(), timeout=600)
    if p.returncode != 0:
        sys.exit("frontier analysis failed (see output above)")
    fr = read_json(out) or {}
    pk = fr.get("peak") or {}
    ledger({"kind": "frontier", "out": str(out), "n_cells": fr.get("n_cells"),
            "peak": {"tag": pk.get("tag"), "val_acc": pk.get("val_acc"),
                     "train_clean_acc": pk.get("train_clean_acc")},
            "front": fr.get("pareto_front"), "floor": floor})
    print(f"frontier: peak {pk.get('tag')} (val {pk.get('val_acc')}, train_clean "
          f"{pk.get('train_clean_acc')}) vs master cell "
          f"{(fr.get('master_ref') or {}).get('val_acc')} | front {fr.get('pareto_front')}")
    for k, v in (fr.get("hints") or {}).items():
        print(f"  {k}: {v}")


 

# ============================== reconcile_probes ==============================
def reconcile_probes():
    """Record probes that completed training but whose ledger write was interrupted."""
    recorded = {r["id"] for r in ledger_tail(500)
                if r.get("kind") == "probe" and r.get("id")}
    started_by_id = {}
    for r in ledger_tail(500):
        if r.get("kind") == "probe_started" and r.get("id"):
            started_by_id[r["id"]] = r
    probes_dir = ROOT / "probes"
    if not probes_dir.exists():
        return
    for pd in sorted(probes_dir.glob("*")):
        if not pd.is_dir():
            continue
        pid = pd.name
        if pid in recorded:
            continue
        started = started_by_id.get(pid)
        if not started:
            continue
        target = started.get("target", "")
        name = "master" if target == "master" else f"exp_{target}"
        seeds = started.get("seeds", [0])
        from_f = started.get("from", 20)
        epochs = started.get("epochs", 5)
        floor = noise_floor()
        deltas, dgaps = [], []
        for s in seeds:
            cand_out = pd / f"{name}_s{s}"
            if not (cand_out / "metrics.json").exists():
                continue
            ctrl_out = ROOT / "controls" / f"{code_hash(MASTER)}_f{from_f}_e{epochs}_s{s}"
            rows = compare(ctrl_out, cand_out)
            if rows:
                deltas.append(last3(rows))
                dgaps.append(last3(rows, "d_gap"))
        if not deltas:
            continue
        d_mean = statistics.mean(deltas)
        dgap_mean = statistics.mean(dgaps)
        v = verdict(d_mean, floor, dgap_mean)
        rec = dict(started)
        rec.pop("ts", None)
        rec.update({"kind": "probe", "status": "ok_recovered",
                    "d_val_acc_last3": round(d_mean, 2),
                    "d_gap_last3": round(dgap_mean, 2),
                    "gap_ok": dgap_mean <= GAP_TOL,
                    "verdict": v + " (recovered from disk)"})
        ledger(rec)
        print(f"  reconciled orphan probe {pid}: Δval {d_mean:+.2f}, Δgap {dgap_mean:+.2f}, "
              f"{len(deltas)}/{len(seeds)} seeds", flush=True)


# ============================== v2: crashes, issues, unfreeze ==============================
def ledger_all():
    if not LEDGER.exists():
        return []
    rows = []
    for line in LEDGER.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    return rows


def record_crash(context, out, target=None, seed=None):
    """A training run crashed (rc != 0, not an early kill). Capture the log tail and
    record it so the agent diagnoses, fixes the code, and reruns — instead of
    logging 'no result' and moving on, which is what every branch did."""
    cid = int(time.time())
    tail = log_tail_text(out)
    try:
        rel = str(Path(out).relative_to(ROOT))
    except ValueError:
        rel = str(out)
    ledger({"kind": "crash", "id": cid, "context": context, "target": target,
            "seed": seed, "out": rel, "log_tail": tail[-2500:], "status": "open"})
    print(f"  CRASH recorded (id {cid}, {context}). This is an UNRESOLVED crash: read the "
          f"log tail (lab tail), FIX the code, and rerun. If it is a harness bug, "
          f"`lab issue new \"...\"`. Only `lab crash resolve {cid} --why ...` to abandon it.",
          flush=True)
    if tail:
        print("\n".join("    " + l for l in tail.splitlines()[-12:]), flush=True)
    return cid


def unresolved_crashes():
    rows = ledger_all()
    resolved = {r.get("id") for r in rows if r.get("kind") == "crash_resolved"}
    out = []
    for c in rows:
        if c.get("kind") != "crash" or c.get("id") in resolved:
            continue
        # auto-resolve if a later run of the same target succeeded
        later_ok = any(
            r.get("ts", 0) > c.get("ts", 0) and str(r.get("target")) == str(c.get("target"))
            and ((r.get("kind") == "confirm" and r.get("status") == "done")
                 or (r.get("kind") == "probe" and str(r.get("status", "")).startswith("ok")))
            for r in rows)
        if not later_ok:
            out.append(c)
    return out


def cmd_crash(argv):
    """List or resolve crashed runs. A round should not end with an unresolved crash."""
    if not argv or argv[0] not in ("show", "resolve"):
        sys.exit('usage: crash show | crash resolve ID --why "fixed by ... / abandoned because ..."')
    if argv[0] == "show":
        cr = unresolved_crashes()
        if not cr:
            print("no unresolved crashes")
        for c in cr:
            print(f"crash {c.get('id')} [{c.get('context')}] target {c.get('target')} "
                  f"seed {c.get('seed')} -> {c.get('out')}")
            tail = (c.get("log_tail") or "").splitlines()[-6:]
            for l in tail:
                print("    " + l)
        return
    ap = argparse.ArgumentParser(prog="crash resolve")
    ap.add_argument("id", type=int)
    ap.add_argument("--why", required=True)
    a = ap.parse_args(argv[1:])
    ledger({"kind": "crash_resolved", "id": a.id, "why": a.why})
    print(f"crash {a.id} resolved: {a.why}")


def cmd_issue(argv):
    """Flag / list / resolve a suspected HARNESS bug (not an experiment result).

    The agent cannot edit src/ (permission-denied), and used to assume the harness
    was infallible. It is not. Record the suspicion here; the operator (or a future
    harness change) fixes it. Uncaught lab-command exceptions are logged here too."""
    if not argv or argv[0] not in ("new", "show", "resolve"):
        sys.exit('usage: issue new "what looks wrong" [--detail "..."] | issue show | issue resolve N')
    if argv[0] == "show":
        issues = open_harness_issues()
        if not issues:
            print("no open harness issues")
        for i, r in enumerate(issues):
            print(f"[{i}] {r.get('context', '?')}: {str(r.get('detail', ''))[:160]}")
        return
    if argv[0] == "resolve":
        ap = argparse.ArgumentParser(prog="issue resolve")
        ap.add_argument("n", type=int)
        a = ap.parse_args(argv[1:])
        if not HARNESS_ISSUES.exists():
            sys.exit("no issues file")
        rows = [json.loads(l) for l in HARNESS_ISSUES.read_text().splitlines() if l.strip()]
        opens = [r for r in rows if r.get("status", "open") == "open"]
        if not 0 <= a.n < len(opens):
            sys.exit(f"index {a.n} out of range (0..{len(opens) - 1})")
        opens[a.n]["status"] = "resolved"
        HARNESS_ISSUES.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        print(f"issue [{a.n}] resolved")
        return
    ap = argparse.ArgumentParser(prog="issue new")
    ap.add_argument("text", nargs="+")
    ap.add_argument("--detail", default="")
    a = ap.parse_args(argv[1:])
    log_harness_issue("agent: " + " ".join(a.text), a.detail or " ".join(a.text))
    ledger({"kind": "harness_issue", "text": " ".join(a.text)})
    print("harness issue recorded (lab issue show). The operator will see it; "
          "you may also propose the fix in NEXT.md.")


def cmd_unfreeze(argv):
    """Request the operator unfreeze a config knob. Frozen generalisation knobs
    (wd, mixup, dropout, ...) are the only surface that can move val on a saturated
    recipe (main's open question #2). The agent cannot flip them, but it can make a
    grounded, logged request; the operator approves by adding the knob to
    agent_state/unfrozen.json. This turns the frozen wall into a negotiable surface."""
    ap = argparse.ArgumentParser(prog="propose-unfreeze")
    ap.add_argument("knob")
    ap.add_argument("--why", required=True, help="the finding/evidence that motivates it")
    a = ap.parse_args(argv)
    if a.knob not in FROZEN:
        sys.exit(f"{a.knob} is not a frozen knob (frozen: {sorted(FROZEN)})")
    if a.knob in unfrozen_knobs():
        print(f"{a.knob} is already unfrozen (operator-approved); use it in --set.")
        return
    ledger({"kind": "unfreeze_request", "knob": a.knob, "why": a.why, "status": "pending"})
    flag = f"\n[UNFREEZE REQUEST] {a.knob}: {a.why}\n  operator: add \"{a.knob}\" to " \
           f"agent_state/unfrozen.json [\"approved\"] to allow it.\n"
    try:
        NEXT.write_text((NEXT.read_text() if NEXT.exists() else "") + flag)
    except OSError:
        pass
    print(f"unfreeze request for {a.knob} logged (operator decision). Recorded in NEXT.md.")


def _resolve_run(spec):
    """A target -> its run dir: master | exp_N | N | an explicit run path."""
    spec = spec.strip()
    if spec == "master":
        return MASTER / "run"
    n = spec[4:] if spec.startswith("exp_") else spec
    if re.fullmatch(r"\d+", n):
        d = code_dir_of(n)
        runs = sorted((d / "runs").glob("full_s*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not runs:
            sys.exit(f"exp_{n} has no full run; pass a run dir instead")
        return runs[0]
    p = Path(spec)
    return p if p.is_absolute() else ROOT / spec


def cmd_significance(argv):
    """Per-sample significance of a target vs a baseline (McNemar + val bootstrap).

    The eval-noise level of the decision rule: it says whether two FIXED models
    differ on the val set, unbiased, with no retraining. It does NOT cover seed
    noise — the caller still needs >=2 seeds. A sub-EPOCHS run is a hint only."""
    ap = argparse.ArgumentParser(prog="significance")
    ap.add_argument("target", help="exp_N or a run dir (the candidate)")
    ap.add_argument("--against", default="master", help="baseline (default master)")
    ap.add_argument("--images", type=int, default=10000)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    ra, rb = _resolve_run(a.against), _resolve_run(a.target)
    for r in (ra, rb):
        if not (r / "state.pt").exists():
            sys.exit(f"{r}/state.pt missing (need a final checkpoint for both runs)")
    script = _analysis_script("significance")
    out = Path(a.out) if a.out else STATE / "analysis" / \
        (re.sub(r"[^\w.-]", "_", f"sig_{a.target}_vs_{a.against}") + ".json")
    print(f"lab significance: {rb} vs {ra} ({a.images} val images, CPU) -> {out}", flush=True)
    p = subprocess.run([sys.executable, str(script), "--run-a", str(ra), "--run-b", str(rb),
                        "--code", str(MASTER), "--images", str(a.images), "--boot", str(a.boot),
                        "--epochs", str(EPOCHS), "--out", str(out)],
                       cwd=str(MASTER), env=_cpu_env(), timeout=7200)
    if p.returncode != 0:
        sys.exit("significance analysis failed (see output above)")
    r = read_json(out) or {}
    ledger({"kind": "significance", "run_a": str(ra), "run_b": str(rb),
            "target": a.target, "delta_acc": r.get("delta_acc"),
            "mcnemar_b": r.get("mcnemar_b"), "mcnemar_c": r.get("mcnemar_c"),
            "mcnemar_p": r.get("mcnemar_p"), "boot_ci80": [r.get("boot_ci80_lo"),
            r.get("boot_ci80_hi")], "is_full": r.get("is_full"), "out": str(out)})
    print(f"(saved to {out}; test a belief on it e.g. metric mcnemar_p op < threshold 0.05 — "
          f"`python3 belief.py test B# SEED {out}`)")


# ============================== v2: landscape probes + dashboard ==============================
def _probe_run(script, run, out, extra=()):
    p = subprocess.run([sys.executable, str(_analysis_script(script)),
                        "--run", str(run), "--code", str(MASTER), "--out", str(out), *extra],
                       cwd=str(MASTER), env=_cpu_env(), timeout=7200)
    if p.returncode != 0:
        sys.exit(f"{script} failed (see output above)")
    return read_json(out) or {}


def cmd_calib(argv):
    """Per-class accuracy + calibration (ECE) of a target's final checkpoint."""
    ap = argparse.ArgumentParser(prog="calib")
    ap.add_argument("target", nargs="?", default="master")
    a = ap.parse_args(argv)
    r = _probe_run("perclass_calibration", _resolve_run(a.target),
                   STATE / "analysis" / "calib.json")
    ledger({"kind": "analysis", "script": "calib", "ece": r.get("ece_overall"),
            "per_class_acc_std": r.get("per_class_acc_std"), "out": "analysis/calib.json"})


def cmd_gradnoise(argv):
    """Gradient-noise scale / SNR of a target's final checkpoint (optimisation dynamics)."""
    ap = argparse.ArgumentParser(prog="gradnoise")
    ap.add_argument("target", nargs="?", default="master")
    a = ap.parse_args(argv)
    r = _probe_run("grad_noise", _resolve_run(a.target), STATE / "analysis" / "gradnoise.json")
    ledger({"kind": "analysis", "script": "gradnoise", "b_simple": r.get("b_simple"),
            "grad_snr_cosine": r.get("grad_snr_cosine"), "out": "analysis/gradnoise.json"})


def cmd_hessian(argv):
    """Top Hessian eigenvalue (sharpness/flatness) of a target. Slower (double backward)."""
    ap = argparse.ArgumentParser(prog="hessian")
    ap.add_argument("target", nargs="?", default="master")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--iters", type=int, default=12)
    a = ap.parse_args(argv)
    r = _probe_run("hessian_spectrum", _resolve_run(a.target), STATE / "analysis" / "hessian.json",
                   ("--batch", str(a.batch), "--iters", str(a.iters)))
    ledger({"kind": "analysis", "script": "hessian",
            "curvature_spectral_radius": r.get("curvature_spectral_radius"),
            "out": "analysis/hessian.json"})


def cmd_landscape(argv):
    """Run the cheap loss-landscape probes on a target (calibration + grad noise; add
    --hessian for the slower sharpness probe), then assemble the dashboard."""
    ap = argparse.ArgumentParser(prog="landscape")
    ap.add_argument("target", nargs="?", default="master")
    ap.add_argument("--hessian", action="store_true", help="also run the (slower) Hessian probe")
    a = ap.parse_args(argv)
    cmd_calib([a.target])
    cmd_gradnoise([a.target])
    if a.hessian:
        cmd_hessian([a.target])
    cmd_dashboard([a.target])


def cmd_dashboard(argv):
    """Assemble the evidence tensor into one view (no GPU): convergence dynamics,
    generalisation gap, calibration, per-class structure, loss-landscape probes, and
    the latest per-sample significance. The agent reads this and updates theory.md;
    the election is a consequence of this model, not a scalar threshold."""
    ap = argparse.ArgumentParser(prog="dashboard")
    ap.add_argument("target", nargs="?", default="master")
    a = ap.parse_args(argv)
    run = _resolve_run(a.target)
    ad = STATE / "analysis"
    m = read_json(run / "metrics.json") or {}
    dyn_last = {}
    dynf = run / "dynamics.jsonl"
    if dynf.exists():
        rows = [json.loads(l) for l in dynf.read_text(errors="replace").splitlines() if l.strip()]
        if rows:
            dyn_last = rows[-1]
    errs = read_json(ad / "errors.json") or {}
    calib = read_json(ad / "calib.json") or {}
    hess = read_json(ad / "hessian.json") or {}
    act = dyn_last.get("act") or {}
    def _dyn(k):           # model-structure fields live top-level or under "act"
        return dyn_last.get(k, act.get(k))
    # PROBLEM structure: is the error semantic (across-superclass) or fine-grained
    # (within)? how uneven are the classes? -> what the task actually demands.
    problem_structure = {
        "within_superclass_error_frac": (errs.get("superclass") or {}).get("within_superclass_error_frac"),
        "superclass_coverage": (errs.get("superclass") or {}).get("coverage"),
        "per_class_acc_std": calib.get("per_class_acc_std"),
        "worst_classes": calib.get("worst_classes"),
        "topk": ((errs.get("per_checkpoint") or {}).get("state.pt") or {}).get("topk"),
    }
    # MODEL structure: representation vs head bottleneck, how much capacity / which
    # inductive biases are actually USED, and sharpness of the minimum.
    model_structure = {
        "ncm_vs_head": errs.get("ncm"),              # NCM>>head: head is the bottleneck
        "fisher_ratio": (errs.get("ncm") or {}).get("mean_fisher_ratio"),  # between/within separability
        "cka_ep20_vs_final": errs.get("cka_ep20_vs_final"),   # is representation still forming?
        "curvature_sharpness": hess.get("curvature_spectral_radius"),
        "attn_entropy": _dyn("attn_entropy"), "branch_ratio": _dyn("branch_ratio"),
        "dead_channels": _dyn("dead_channels"), "logit_std": _dyn("logit_std"),
    }
    db = {
        "target": a.target,
        "val_acc_final": m.get("final_val_acc"),
        "val_acc_ewma": tail_ewma(m.get("curve_val_acc") or []),
        "train_val_gap": tail_gap(m),
        "dynamics_last_epoch": {k: dyn_last.get(k) for k in
            ("epoch", "lr", "val_loss", "train_clean_loss", "gap_pts", "val_ece") if k in dyn_last},
        "problem_structure": {k: v for k, v in problem_structure.items() if v is not None},
        "model_structure": {k: v for k, v in model_structure.items() if v is not None},
        "calibration": calib or None,
        "grad_noise": read_json(ad / "gradnoise.json"),
        "hessian": hess or None,
        "curves": (read_json(ad / "curves.json") or {}).get("steps"),
        "frontier_peak": (read_json(ad / "frontier.json") or {}).get("peak"),
        "latest_significance": next((r for r in reversed(ledger_all())
                                     if r.get("kind") == "significance"), None),
    }
    ad.mkdir(parents=True, exist_ok=True)
    (ad / "dashboard.json").write_text(json.dumps(db, indent=1))
    g = db["train_val_gap"]
    print(f"== dashboard [{a.target}] ==")
    print(f"val {db['val_acc_final']} (ewma {db['val_acc_ewma']}) | gap "
          f"{'n/a' if g is None else round(g, 2)} | last epoch {db['dynamics_last_epoch']}")
    print(f"  PROBLEM structure: {json.dumps(db['problem_structure'])[:200] or '(run lab errors/calib)'}")
    print(f"  MODEL structure:   {json.dumps(db['model_structure'])[:200] or '(run lab errors/landscape)'}")
    print(f"  grad noise: {json.dumps(db['grad_noise'])[:120] if db['grad_noise'] else '(run lab gradnoise)'}")
    print(f"  -> explain the gap as a model<->problem mismatch in theory.md; "
          f"the next experiment is a PREDICTION of it (full dashboard: {ad / 'dashboard.json'})")


def cmd_know(argv):
    """Update the canonical knowledge state K (the harness's 'weights'). Each op
    validates against beliefs/findings and re-renders theory.md. K is the thing that
    learns; you update it every round and derive the next step from it (`lab next`)."""
    import knowledge as K
    usage = ('usage: know show | bias "..." --from F# | problem "..." --from F# | '
             'mechanism "..." --belief B# --from F#[,F#] --explains 0.3 | '
             'ruleout "..." --by <id> | ask "..." --metric M --info 0.8 | resolve Q#')
    if not argv:
        sys.exit(usage)
    sub, rest = argv[0], argv[1:]
    k = K.load()
    finds = {f["id"] for f in (read_json(FINDINGS) or [])}
    bels = {b["id"] for b in (read_json(BELIEFS) or [])}

    def _from(args):
        if "--from" in args:
            i = args.index("--from")
            return [x.strip() for x in args[i + 1].split(",") if x.strip()], args[:i] + args[i + 2:]
        return [], args

    try:
        if sub == "show":
            print(K.render_theory(k, read_json(BELIEFS) or []))
            return
        if sub in ("bias", "problem"):
            fids, rest = _from(rest)
            kind = "model_biases" if sub == "bias" else "problem_structure"
            it = K.add_structural(k, kind, " ".join(rest), fids, finds)
            print(f"{it['id']} added")
        elif sub == "mechanism":
            ap = argparse.ArgumentParser(prog="know mechanism")
            ap.add_argument("claim", nargs="+")
            ap.add_argument("--belief", required=True)
            ap.add_argument("--from", dest="frm", default="")
            ap.add_argument("--explains", type=float, required=True)
            a = ap.parse_args(rest)
            fids = [x.strip() for x in a.frm.split(",") if x.strip()]
            it = K.add_mechanism(k, " ".join(a.claim), a.belief, fids, a.explains, bels, finds)
            print(f"{it['id']} added (belief {a.belief}, explains {a.explains})")
        elif sub == "ruleout":
            ap = argparse.ArgumentParser(prog="know ruleout")
            ap.add_argument("claim", nargs="+")
            ap.add_argument("--by", required=True, help="the result/belief id that killed it")
            a = ap.parse_args(rest)
            it = K.rule_out(k, " ".join(a.claim), a.by)
            print("ruled out" if it else "already ruled out (monotone; no-op)")
        elif sub == "ask":
            ap = argparse.ArgumentParser(prog="know ask")
            ap.add_argument("question", nargs="+")
            ap.add_argument("--metric", default="")
            ap.add_argument("--info", type=float, default=0.5)
            a = ap.parse_args(rest)
            it = K.ask(k, " ".join(a.question), a.metric, a.info)
            print(f"{it['id']} registered (info {a.info})")
        elif sub == "resolve":
            K.resolve(k, rest[0] if rest else "")
            print("resolved")
        else:
            sys.exit(usage)
    except (ValueError, IndexError) as e:
        sys.exit(f"knowledge update refused: {e}")
    K.save(k)


def cmd_next(argv):
    """policy(K): the most-informative next action derived from the knowledge state.
    Derive the next step from what is known — do not free-sample a knob."""
    import knowledge as K
    k = K.load()
    ranked = K.rank_next(k)
    lo = K.loss(k, read_json(BELIEFS) or [])
    print(f"knowledge loss: unexplained {lo['unexplained']} | established {lo['n_established']} "
          f"| open {lo['n_open']} | churn {lo['churn']}")
    if not ranked:
        if not (read_json(FINDINGS) or []):
            print("no open questions and no findings yet -> MEASURE first (`lab dashboard`, "
                  "`lab errors`), register findings, then `lab know ask`.")
        else:
            print("no open questions -> register the ignorance frontier with `lab know ask`.")
        return
    print("most-informative next tests (derived from K; ruled-out excluded):")
    for q in ranked[:5]:
        print(f"  [{q['id']}] info {q.get('info_value')}  {q['question']}  (metric {q.get('metric')})")
    print("Pick the top one, or justify in theory.md why a lower-ranked test is better now.")


def cmd_loss(argv):
    """The learning curve: knowledge loss over rounds (should fall and flatten)."""
    import knowledge as K
    k = K.load()
    cur = K.loss(k, read_json(BELIEFS) or [])
    print(f"current: unexplained {cur['unexplained']} | established {cur['n_established']}"
          f"/{cur['n_mechanisms']} mechanisms | open {cur['n_open']} | churn {cur['churn']}")
    hist = k.get("loss_history", [])
    if hist:
        print("history (round: unexplained, established, churn):")
        for e in hist[-12:]:
            print(f"  r{e.get('round')}: {e.get('unexplained')}  est={e.get('n_established')}  "
                  f"churn={e.get('churn')}")


def cmd_trajectory(argv):
    """Render the 12h arc from trajectory.jsonl + ledger.jsonl into trajectory.md:
    per round — reset reasons, the experiment events that happened, the causal model
    (theory.md) at that point, and master accuracy. This is the hand-off artifact a
    fresh session reads to reconstruct the run and pick the next step."""
    ap = argparse.ArgumentParser(prog="trajectory")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tail", type=int, default=0, help="only the last N rounds (0 = all)")
    a = ap.parse_args(argv)
    traj = []
    if TRAJECTORY.exists():
        for l in TRAJECTORY.read_text().splitlines():
            try:
                traj.append(json.loads(l))
            except Exception:
                pass
    led = ledger_all()
    starts = {e["rnd"]: e["ts"] for e in traj
              if e.get("event") == "round" and e.get("phase") == "start"}
    INTERESTING = {"finding", "belief_new", "belief_test", "probe", "confirm", "promote",
                   "promote_refused", "significance", "analysis", "crash", "harness_issue",
                   "unfreeze_request", "operator_decision", "precheck_failed", "new", "frontier"}
    ends = [e for e in traj if e.get("event") == "round" and e.get("phase") == "end"]
    if a.tail:
        ends = ends[-a.tail:]
    out = ["# Trajectory\n"]
    sess = next((e for e in traj if e.get("event") == "session_start"), None)
    if sess:
        out.append(f"session start: {sess.get('engine')}, {sess.get('hours')}h, "
                   f"master {sess.get('master_final_val_acc')} ({sess.get('master_hash')})\n")
    for e in ends:
        rnd, t1 = e.get("rnd"), e.get("ts", 0)
        t0 = starts.get(rnd, 0)
        evs = [r for r in led if t0 <= r.get("ts", 0) <= t1 and r.get("kind") in INTERESTING]
        resets = [r for r in traj if r.get("event") == "reset" and t0 <= r.get("ts", 0) <= t1]
        out.append(f"## round {rnd}  (turns {e.get('turns')}, ctx {e.get('ctx')}, "
                   f"master {e.get('master_final_val_acc')}, "
                   f"beliefs est={e.get('beliefs', {}).get('established')})")
        for r in resets:
            out.append(f"  [reset: {r.get('reason')}]")
        if evs:
            for r in evs:
                out.append("  - " + summarize(r))
        else:
            out.append("  (no experiment events — doc edits only)")
        th = (e.get("theory") or "").strip()
        if th:
            first = [l for l in th.splitlines() if l.strip() and not l.startswith("#")][:3]
            if first:
                out.append("  theory: " + " / ".join(x.strip() for x in first))
    end = next((e for e in reversed(traj) if e.get("event") == "session_end"), None)
    if end:
        out.append(f"\nsession end: master {end.get('master_final_val_acc')} "
                   f"({end.get('master_hash')})")
    text = "\n".join(out) + "\n"
    dest = Path(a.out) if a.out else ROOT / "trajectory.md"
    dest.write_text(text)
    print(text[-4000:])
    print(f"(full trajectory -> {dest}; {len(ends)} rounds)")


# ============================== COMMANDS ==============================
COMMANDS = {
    "status": cmd_status,
    "summary": cmd_summary,
    "new": cmd_new,
    "smoke": cmd_smoke,
    "analyze": cmd_analyze,
    "probe": cmd_probe,
    "noise": cmd_noise,
    "confirm": cmd_confirm,
    "promote": promote.cmd_promote,
    "verify-master": promote.cmd_verify_master,
    "hyp": cmd_hyp,
    "finding": cmd_finding,
    "crash": cmd_crash,
    "issue": cmd_issue,
    "propose-unfreeze": cmd_unfreeze,
    "tail": cmd_tail,
    "kill": cmd_kill,
    "wait": cmd_wait,
    "diff": cmd_diff,
    "compare": cmd_compare,
    # measurement frameworks (why-not-90% decomposition; order: errors -> curve -> frontier)
    "errors": cmd_errors,
    "curve": cmd_curve,
    "frontier": cmd_frontier,
    "significance": cmd_significance,
    "calib": cmd_calib,
    "gradnoise": cmd_gradnoise,
    "hessian": cmd_hessian,
    "landscape": cmd_landscape,
    "dashboard": cmd_dashboard,
    "trajectory": cmd_trajectory,
    "know": cmd_know,
    "next": cmd_next,
    "loss": cmd_loss,
}
