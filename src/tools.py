"""Training tools and lab commands: Job/run_jobs, probe/confirm helpers,
and every cmd_* subcommand wired into COMMANDS."""

import argparse, json, os, re, shutil, signal, statistics, subprocess, sys, time
from pathlib import Path

import diagnose
import promote
from utils import *


# ============================== Job / run_jobs ==============================
class Job:
    def __init__(self, name, code_dir, out_dir, env, kill_ref=None,
                 target=None, seed=None, allow_kill=False):
        self.name, self.code_dir, self.out, self.env = name, Path(code_dir), Path(out_dir), env
        self.kill_ref = kill_ref
        self.target = target
        self.seed = seed
        self.allow_kill = allow_kill
        self.proc, self.rc, self.killed, self.logf = None, None, False, None
        self.t0, self.dur = None, None

    def launch(self, gpus):
        restore_owned(self.code_dir)
        if self.out.exists():
            shutil.rmtree(self.out)
        self.out.mkdir(parents=True)
        (self.out / "CODE_HASH").write_text(code_hash(self.code_dir))
        (self.out / "HOOKS").write_text(json.dumps(run_hooks(self.env), indent=1))
        n = len(gpus.split(","))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, PYTHONUNBUFFERED="1",
                   OMP_NUM_THREADS="2", HARNESS_OUT=str(self.out), **self.env)
        if os.environ.get("HARNESS_UNFREEZE_EPOCHS") == "1":
            env["HARNESS_UNFREEZE_EPOCHS"] = "1"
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
        """Early kill for cheap probes only, never for confirm runs.

        A killed run is not evidence: a slow-burning run can cross over late
        (the old kill at ep20 cut runs that were gaining 1–3 pts/epoch).
        Even for probes, refuse to kill a curve that is still climbing fast.
        """
        if not self.allow_kill or not self.kill_ref:
            return None
        curve = (read_json(self.out / "metrics.json") or {}).get("curve_val_acc", [])
        n = len(curve)
        if n < KILL_FROM_EPOCH or n > len(self.kill_ref):
            return None
        gain = curve[-1] - curve[-2] if n >= 2 else 0.0
        if gain > 0.5:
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
def parse_hooks(specs):
    """Turn ['EMA_DECAY=0.995', 'TTA=1'] into a validated hook env dict."""
    env = {}
    for spec in specs or []:
        if "=" not in spec:
            sys.exit(f"bad --hook {spec!r}; use KEY=VALUE (keys: {', '.join(HOOK_KEYS)})")
        k, v = spec.split("=", 1)
        k = k.strip().upper()
        if k not in HOOK_ENV:
            sys.exit(f"unknown hook {k!r}; legal hooks: {', '.join(HOOK_KEYS)}")
        env[HOOK_ENV[k]] = v.strip()
    # Validate numeric/range on the hook side too (train.py enforces at runtime)
    if env.get("HARNESS_EMA_DECAY"):
        try:
            d = float(env["HARNESS_EMA_DECAY"])
            assert 0.5 < d < 1.0
        except Exception:
            sys.exit("HARNESS_EMA_DECAY must be in (0.5, 1.0), e.g. 0.995")
    if env.get("HARNESS_SWA_START"):
        try:
            assert 1 <= int(env["HARNESS_SWA_START"]) <= EPOCHS
        except Exception:
            sys.exit(f"HARNESS_SWA_START must be in 1..{EPOCHS}")
    if env.get("HARNESS_TTA") and env["HARNESS_TTA"] != "1":
        sys.exit("HARNESS_TTA accepts only 1")
    if env.get("HARNESS_LOGIT_ADJUST") and env["HARNESS_LOGIT_ADJUST"] != "auto":
        sys.exit("HARNESS_LOGIT_ADJUST accepts only 'auto'")
    return env


def probe_env(frm, epochs, seed, overrides, hooks=None):
    env = {"HARNESS_SEED": str(seed), "HARNESS_STOP_EPOCH": str(frm + epochs)}
    if frm:
        env["HARNESS_RESUME"] = str(MASTER / "run" / f"ckpt_ep{frm}.pt")
    if overrides:
        env["HARNESS_SET"] = json.dumps(overrides)
    env.update(hook_env(hooks))
    return env


def control_key(frm, epochs):
    """Controls are keyed by recipe hash + train_hash + branch + horizon.

    train_hash covers train.py/analyze.py/frozen policy; the hook signature is
    added per job so a hooked candidate is never compared to a plain control.
    """
    return f"{code_hash(MASTER)}_{train_hash()}_f{frm}_e{epochs}"


def control_job(frm, epochs, seed, hooks=None):
    hooks = effective_hooks(hooks)
    sig = hook_signature(hooks)
    out = ROOT / "controls" / f"{control_key(frm, epochs)}_s{seed}_{sig}"
    m = read_json(out / "metrics.json")
    cached_hooks = read_json(out / "HOOKS") or m.get("harness_hooks") or {}
    want_hooks = {HOOK_ENV[k]: str(v) for k, v in hooks.items()}
    if (m and m.get("epochs_done") == frm + epochs and not (out / "KILLED").exists()
            and {k: str(v) for k, v in cached_hooks.items() if v} == want_hooks):
        return out, None
    return out, Job(f"control (master, seed {seed}, {sig})", MASTER, out,
                    probe_env(frm, epochs, seed, {}, hooks),
                    allow_kill=KILL_PROBES)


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


def diagnosis_card(cid):
    """Load a Mechanism Card by id from DIAGNOSTICS."""
    if not cid:
        return None
    p = DIAGNOSTICS / f"{cid}.json"
    return read_json(p)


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
    ap.add_argument("--hyp", required=True,
                    help="registered H# whose --diagnosis matches a Mechanism Card")
    ap.add_argument("--diagnosis", required=True,
                    help="Mechanism Card id (D#) from `lab diagnose`")
    ap.add_argument("--belief", default=None,
                    help="belief.py id (B#) this probe tests; must be registered BEFORE the probe")
    ap.add_argument("--hook", action="append", default=[],
                    help="harness-owned mechanism hook KEY=VALUE (repeatable; see lab status)")
    ap.add_argument("--from", dest="frm", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--set", default="{}")
    a = ap.parse_args(argv)

    seeds = [a.seed] if a.seed is not None else [int(s) for s in a.seeds.split(",")]

    errors, overrides, hooks = [], {}, {}
    card = diagnosis_card(a.diagnosis)
    if not card:
        errors.append(f"--diagnosis {a.diagnosis} is not a Mechanism Card "
                      "(run `lab diagnose` first and cite its D#)")
    hs = read_json(HYP) or []
    hyp = next((h for h in hs if h.get("id") == a.hyp), None)
    if not hyp:
        errors.append(f"--hyp {a.hyp} is not registered (lab hyp new \"claim\" --diagnosis D# first)")
    elif card and hyp.get("diagnosis") != a.diagnosis:
        errors.append(f"--hyp {a.hyp} was registered on card {hyp.get('diagnosis')}, "
                      f"not {a.diagnosis}")
    if a.belief:
        bs = read_json(BELIEFS) or []
        b = next((x for x in bs if x.get("id") == a.belief), None)
        if not b:
            errors.append(f"--belief {a.belief} is not registered "
                          "(python3 belief.py new ... before the probe)")
        elif card and b.get("diagnosis") != a.diagnosis:
            errors.append(f"--belief {a.belief} is registered on card {b.get('diagnosis')}, "
                          f"not {a.diagnosis}")
    hooks_for_floor = parse_hooks(a.hook) if not any('=' not in h for h in a.hook) else {}
    try:
        overrides = json.loads(a.set)
        assert isinstance(overrides, dict)
    except Exception:
        errors.append("--set must be a JSON object")
        overrides = {}
    try:
        explicit = parse_hooks(a.hook)
        hooks = effective_hooks(explicit)
    except SystemExit as exc:
        errors.append(str(exc))
        explicit, hooks = {}, effective_hooks()
    floor = noise_floor(a.frm, a.epochs, hooks)
    if floor is None:
        hooked = bool(explicit) or bool(master_hooks())
        errors.append(f"no paired noise calibration for --from {a.frm} --epochs {a.epochs}"
                      + (" with these hooks" if hooked else "")
                      + f"; run `lab noise --from {a.frm} --epochs {a.epochs}"
                      + (" --hook ..." if hooked else "") + "` first")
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
    master_fz = frozen_values(MASTER / "config.py")
    errors += [f"--set may not change frozen {k}" for k in overrides
               if k in frozen_keys() or k in master_fz]
    t = a.target
    sig = hook_signature(hooks)
    if not errors:
        d = code_dir_of(t)
        if not d.exists():
            errors.append(f"{d.name} missing (run: new {t})")
        else:
            errors += [f"{d.name}: {v}" for v in precheck(d)]
            if not errors and code_hash(d) == code_hash(MASTER) and not overrides and not explicit:
                errors.append(f"{d.name} is identical to master and has no --set/--hook: nothing to test")
    if errors:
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
        ctrl_out, ctrl_job = control_job(a.frm, a.epochs, s, hooks)
        ctrl_cached[s] = (ctrl_out, ctrl_job)
        if ctrl_job:
            jobs_to_run.append(ctrl_job)
        cand_out = probe_dir / f"{name}_s{s}_{sig}"
        cand = Job(name, code_dir_of(t), cand_out,
                   probe_env(a.frm, a.epochs, s, overrides, hooks),
                   target=str(t), seed=s, allow_kill=KILL_PROBES)
        cand_jobs.append((s, cand))
        jobs_to_run.append(cand)

    rec = {"id": pid, "hyp": a.hyp, "diagnosis": a.diagnosis, "belief": a.belief,
           "target": t, "why": a.why, "predict": a.predict,
           "from": a.frm, "epochs": a.epochs, "seeds": seeds,
           "set": overrides, "hooks": hooks, "hook_sig": sig,
           "code_hash": code_hash(code_dir_of(t)),
           "diff_lines": len(diff.splitlines()), "out": str(probe_dir.relative_to(ROOT))}
    ledger({"kind": "probe_started", **rec})
    link_hyp(a.hyp, pid)

    print(f"PRECHECK OK. probe {pid} ({a.diagnosis}/{a.hyp}): branch epoch {a.frm}, "
          f"{a.epochs} epochs, seeds {seeds}, hooks {sig}, floor ±{floor}, GPUs {TRAIN_GPUS}, "
          f"control {'cached' if all(v[1] is None for v in ctrl_cached.values()) else 'runs first'}",
          flush=True)
    run_jobs(jobs_to_run)

    pred = predicted_value(a.predict)
    rec["kind"] = "probe"

    all_rows, deltas = [], []
    for s, cand in cand_jobs:
        ctrl_out, _ = ctrl_cached[s]
        if cand.rc != 0:
            print(f"seed {s}: no result (crash)")
            continue
        rows = compare(ctrl_out, cand.out)
        if not rows:
            continue
        print(f"\n== {cand.name} seed {s} vs control ({sig}) ==")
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
    floor_k = round(floor / k ** 0.5, 2)
    v = verdict(d_mean, floor_k, dgap_mean)
    sign_ok = None if pred is None else (pred > 0) == (d_mean > 0)
    print(f"\n== summary over {k} seed(s): Δval_acc {d_mean:+.2f} "
          f"(per seed: {per_seed}), Δgap {dgap_mean:+.2f} (limit +{GAP_TOL}) -> {v}; "
          f"you predicted {a.predict}"
          + ("" if sign_ok is None else f" (direction {'right' if sign_ok else 'WRONG'})"))
    ledger({**rec, "status": "ok",
            "d_val_acc_last3": round(d_mean, 2), "d_val_acc_seeds": deltas,
            "d_gap_last3": round(dgap_mean, 2), "gap_ok": dgap_mean <= GAP_TOL,
            "verdict": v, "direction_right": sign_ok})


# ============================== noise ==============================
def measure_noise(frm=20, epochs=5, n_seeds=NOISE_SEEDS, hooks=None):
    """Paired probe noise floor for ONE (from, epochs, hooks) calibration.

    The floor is always measured on the SAME branch/horizon as the probes it
    judges: a 5-epoch probe floor (~1.5 pts) must never be used to accept a
    40-epoch full run (seed spread ~0.3 pts).
    """
    hooks = effective_hooks(hooks)
    sig = hook_signature(hooks)
    key = f"f{frm}_e{epochs}"
    print(f"Measuring paired probe noise floor ({key}, hooks {sig}, "
          f"seeds 1..{n_seeds} vs control seed 0)...", flush=True)
    ctrl_out, ctrl_job = control_job(frm, epochs, 0, hooks)
    nulls = [Job(f"null seed {s}", MASTER,
                 ROOT / "noise" / f"{control_key(frm, epochs)}_s{s}_{sig}",
                 probe_env(frm, epochs, s, {}, hooks), allow_kill=KILL_PROBES)
             for s in range(1, n_seeds + 1)]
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
        return None
    ns = len(samples)
    rms = (sum(x * x for x in samples) / ns) ** 0.5
    sigma_hi = rms * SIGMA_UB80.get(ns, 1.2)
    floor = max(2 * sigma_hi, 0.15)
    n = read_json(NOISE_FILE) or {}
    cal = {"from": frm, "epochs": epochs, "hooks": hooks, "hook_sig": sig,
           "probe_samples": samples, "n_samples": ns, "paired_rms": round(rms, 3),
           "sigma_ub80": round(sigma_hi, 3), "floor": round(floor, 2),
           "note": "paired delta vs control seed 0; floor = max(2 * rms * SIGMA_UB80[n], 0.15) "
                   "for ONE seed; a k-seed mean is compared with floor/sqrt(k)"}
    n.setdefault("calibrations", {})[key if sig == "plain" else f"{key}_{sig}"] = cal
    if sig == "plain" and (frm, epochs) == (20, 5):
        n.update({"from": frm, "epochs": epochs, "probe_samples": samples,
                  "n_samples": ns, "paired_rms": round(rms, 3), "floor": round(floor, 2)})
    NOISE_FILE.write_text(json.dumps(n, indent=1))
    ledger({"kind": "calibration", "scope": "probe", "calibration": key,
            "hook_sig": sig, "floor": round(floor, 2), "n_samples": ns})
    print(f"noise floor ({key}, {sig}): ±{floor:.2f} pts (rms {rms:.2f} over {ns} samples, "
          f"x{SIGMA_UB80.get(ns, 1.2)} upper bound; samples {samples})")
    return floor


def cmd_noise(argv):
    ap = argparse.ArgumentParser(prog="noise")
    ap.add_argument("--from", dest="frm", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=NOISE_SEEDS)
    ap.add_argument("--hook", action="append", default=[])
    a = ap.parse_args(argv)
    if a.frm not in (0,) + BRANCH_EPOCHS or not 1 <= a.epochs <= MAX_PROBE_EPOCHS:
        sys.exit(f"invalid --from/--epochs; from {(0,) + BRANCH_EPOCHS}, epochs 1..{MAX_PROBE_EPOCHS}")
    measure_noise(a.frm, a.epochs, a.seeds, parse_hooks(a.hook))


def cmd_calibrate(argv):
    """Measure full-run seed variance of master on the current recipe.

    Promotion thresholds are derived from this sigma, not from a 5-epoch probe
    noise floor. Requires >= 2 full master seeds (default 3, including seed 0).
    """
    ap = argparse.ArgumentParser(prog="calibrate")
    ap.add_argument("--seeds", type=int, default=3,
                    help="number of full master reference runs INCLUDING seed 0 (default 3)")
    a = ap.parse_args(argv)
    if a.seeds < 2 or a.seeds > 8:
        sys.exit("--seeds must be 2..8")
    m0 = read_json(MASTER / "run" / "metrics.json") or {}
    base = m0.get("final_val_acc")
    if base is None:
        sys.exit("master/run/metrics.json has no final_val_acc")
    th = train_hash()
    finals = [base]
    jobs = []
    for s in range(1, a.seeds):
        out = ROOT / "noise" / f"full_s{s}_{th}"
        m = read_json(out / "metrics.json")
        if (m and m.get("epochs_done") == EPOCHS and not (out / "KILLED").exists()
                and (out / "CODE_HASH").exists()
                and (out / "CODE_HASH").read_text().strip() == code_hash(MASTER)):
            finals.append(m["final_val_acc"])
            print(f"  cached master reference seed {s}: {m['final_val_acc']}", flush=True)
        else:
            jobs.append(Job(f"master reference seed {s}", MASTER, out,
                            {"HARNESS_SEED": str(s), **hook_env()}, target="master", seed=s))
    if jobs:
        print(f"Measuring {len(jobs)} full master reference run(s) for full-run sigma...", flush=True)
        run_jobs(jobs)
        for j in jobs:
            m = read_json(j.out / "metrics.json") or {}
            if j.rc == 0 and m.get("final_val_acc") is not None:
                finals.append(m["final_val_acc"])
    if len(finals) < 2:
        sys.exit("calibration failed: fewer than 2 master reference seeds")
    sigma = round(statistics.stdev(finals), 3) if len(finals) >= 3 else round(
        abs(finals[1] - finals[0]) / 2 ** 0.5, 3)
    n = read_json(NOISE_FILE) or {}
    n["full_run_refs"] = {"train_hash": th, "seeds": len(finals),
                          "final_val_acc": [round(x, 3) for x in finals]}
    if len(finals) >= 3:
        n["full_run_sigma"] = max(0.35, sigma)
        n["full_run_seed_delta"] = round(max(finals) - min(finals), 2)
    NOISE_FILE.write_text(json.dumps(n, indent=1))
    ledger({"kind": "calibration", "scope": "full_run", "train_hash": th,
            "seeds": len(finals), "full_run_sigma": max(0.35, sigma),
            "full_run_threshold": full_run_threshold()})
    print(f"full-run sigma = {max(0.35, sigma):.3f} over {len(finals)} master seeds {finals}; "
          f"2-seed promotion threshold ~ {full_run_threshold()}")
    print(promote.promotion_rule())


# ============================== confirm ==============================
def confirm_run(t, s, a, master_m, hooks=None):
    hooks = effective_hooks(hooks)
    sig = hook_signature(hooks)
    mf, mgap = master_m.get("final_val_acc"), tail_gap(master_m)
    out = code_dir_of(t) / "runs" / f"full_s{s}_{sig}"
    j = Job(f"exp_{t} seed {s} ({sig})", code_dir_of(t), out,
            {"HARNESS_SEED": str(s), **hook_env(hooks)},
            kill_ref=master_m.get("curve_val_acc") if KILL_CONFIRM else None,
            target=str(t), seed=s, allow_kill=KILL_CONFIRM)
    run_jobs([j])
    m = read_json(j.out / "metrics.json") or {}
    status = "killed" if j.killed else (
        "done" if m.get("epochs_done") == EPOCHS and j.rc == 0 else "crashed")
    g = tail_gap(m)
    rid = f"confirm_{t}_s{s}_{sig}"
    rec = {"id": rid, "kind": "confirm", "hyp": a.hyp, "diagnosis": a.diagnosis,
           "target": t, "seed": s, "why": a.why, "predict": a.predict,
           "hooks": hooks, "hook_sig": sig, "status": status,
           "code_hash": code_hash(code_dir_of(t)), "train_hash": train_hash(),
           "out": str(j.out.relative_to(ROOT)),
           "final_val_acc": m.get("final_val_acc"), "val_acc": m.get("val_acc"),
           "master_final_val_acc": mf,
           "gap": None if g is None else round(g, 2),
           "master_gap": None if mgap is None else round(mgap, 2)}
    for k in ("ema_final_val_acc", "swa_final_val_acc", "tta_val_acc", "logit_adjust"):
        if k in m:
            rec[k] = m[k]
    if status == "done" and mf is not None:
        rec["delta"] = round(m["final_val_acc"] - mf, 2)
        if g is not None and mgap is not None:
            rec["d_gap"] = round(g - mgap, 2)
    ledger(rec)
    link_hyp(a.hyp, rid)
    print(f"exp_{t} seed {s} ({sig}): {status}; final_val_acc {m.get('final_val_acc')} "
          f"(master {mf}, Δ {rec.get('delta')}); best {m.get('val_acc')} @ep{m.get('best_epoch')}; "
          f"gap {rec['gap']} (master {rec['master_gap']}, Δgap {rec.get('d_gap')})")
    return rec


def reconcile_confirms(target=None, hyp=None, diagnosis=None, sig=None):
    """Aggregate confirm records into a seed-aware, gate-checked summary.

    A killed or crashed run is never counted as evidence, and a summary is
    only written when >= MIN_CONFIRM_SEEDS distinct completed seeds exist for
    the SAME recipe (code_hash + train_hash + hooks).
    """
    h = code_hash(code_dir_of(target)) if target is not None else None
    th = train_hash()
    recs = [r for r in ledger_tail(2000)
            if r.get("kind") == "confirm"
            and (target is None or str(r.get("target")) == str(target))
            and (hyp is None or r.get("hyp") == hyp)
            and (diagnosis is None or r.get("diagnosis") == diagnosis)
            and (sig is None or r.get("hook_sig") == sig)
            and r.get("train_hash") == th
            and (h is None or r.get("code_hash") == h)]
    if not recs:
        return None
    tgt = str(target if target is not None else recs[-1]["target"])
    hyp = hyp or recs[-1].get("hyp")
    diagnosis = diagnosis or recs[-1].get("diagnosis")
    sig = sig or recs[-1].get("hook_sig", "plain")
    done = {}
    killed = 0
    for r in recs:
        if r.get("status") == "done" and r.get("delta") is not None:
            done[int(r["seed"])] = r
        elif r.get("status") in ("killed", "crashed"):
            killed += 1
    seeds = sorted(done)
    if len(seeds) < MIN_CONFIRM_SEEDS:
        print(f"  confirm gate for exp_{tgt} ({sig}): {len(seeds)}/{MIN_CONFIRM_SEEDS} "
              f"completed seeds (killed/crashed {killed} do NOT count as evidence)")
        return None
    deltas = [done[s]["delta"] for s in seeds]
    dgaps = [done[s].get("d_gap") for s in seeds if done[s].get("d_gap") is not None]
    mean_delta = round(statistics.mean(deltas), 2)
    mean_dgap = round(statistics.mean(dgaps), 2) if dgaps else None
    thr = full_run_threshold(n_tests=tests_since_reset(), k_seeds=len(seeds))
    passes = (mean_delta > thr and killed == 0
              and (mean_dgap is None or mean_dgap <= GAP_TOL))
    rid = f"confirm_summary_{tgt}_{sig}"
    out = {"id": rid, "kind": "confirm_summary", "target": tgt, "hyp": hyp,
           "diagnosis": diagnosis, "hook_sig": sig, "seeds": seeds,
           "deltas": deltas, "mean_delta": mean_delta,
           "d_gap": mean_dgap, "threshold": thr, "killed": killed,
           "passes": passes}
    # Avoid duplicate identical summaries
    last = ledger_tail(1)
    if not (last and last[0].get("kind") == "confirm_summary"
            and all(last[0].get(k) == out[k] for k in ("target", "hook_sig", "seeds", "mean_delta"))):
        ledger(out)
    print(f"  confirm gate exp_{tgt} ({sig}, {len(seeds)} seeds {seeds}): mean Δ "
          f"{mean_delta:+.2f} vs threshold {thr:+.2f}, Δgap {mean_dgap} "
          f"(limit +{GAP_TOL}) -> {'PASS' if passes else 'FAIL'}"
          + (f" [{killed} killed/crashed]" if killed else ""))
    return out


def cmd_confirm(argv):
    ap = argparse.ArgumentParser(prog="confirm")
    ap.add_argument("target")
    ap.add_argument("--why", required=True)
    ap.add_argument("--predict", required=True)
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--diagnosis", required=True)
    ap.add_argument("--hook", action="append", default=[],
                    help="harness-owned mechanism hook KEY=VALUE (repeatable)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", default="0,1")
    a = ap.parse_args(argv)
    if a.seed is not None:
        if a.seeds != "0,1":
            ap.error("give --seed or --seeds, not both")
        a.seeds = str(a.seed)
    seeds = [int(s) for s in a.seeds.split(",")]
    if len(set(seeds)) != len(seeds):
        sys.exit("duplicate seeds in --seeds")
    if len(seeds) < MIN_CONFIRM_SEEDS:
        sys.exit(f"REFUSED: confirm requires >= {MIN_CONFIRM_SEEDS} distinct seeds "
                 "(there is no single-seed shortcut); use `lab probe` for cheap checks")
    errors, hooks = [], {}
    card = diagnosis_card(a.diagnosis)
    if not card:
        errors.append(f"--diagnosis {a.diagnosis} is not a Mechanism Card (run `lab diagnose` first)")
    hyp = next((h for h in (read_json(HYP) or []) if h.get("id") == a.hyp), None)
    if not hyp:
        errors.append(f"--hyp {a.hyp} is not registered (lab hyp new \"claim\" --diagnosis D# first)")
    elif card and hyp.get("diagnosis") != a.diagnosis:
        errors.append(f"--hyp {a.hyp} was registered on {hyp.get('diagnosis')}, not {a.diagnosis}")
    try:
        explicit = parse_hooks(a.hook)
        hooks = effective_hooks(explicit)
        sig = hook_signature(hooks)
    except SystemExit as exc:
        errors.append(str(exc))
        sig = hook_signature()
    t = a.target
    if t == "master":
        errors.append("confirm an exp_N, not master (use `lab calibrate` for master references)")
    else:
        d = code_dir_of(t)
        if not d.exists():
            errors.append(f"{d.name} missing (run: new {t})")
        else:
            errors += [f"{d.name}: {v}" for v in precheck(d)]
            if not explicit and code_hash(d) == code_hash(MASTER):
                errors.append(f"{d.name} is identical to master and has no --hook: "
                              "nothing to test (use `lab calibrate` for master references)")
    if errors:
        print("PRECHECK FAILED:\n" + "\n".join("  - " + e for e in errors) + "\nNothing was run.")
        sys.exit(1)

    master_m = read_json(MASTER / "run" / "metrics.json") or {}
    print(f"PRECHECK OK. exp_{t} ({a.diagnosis}/{a.hyp}, {sig}), "
          f"{len(seeds)} seed(s) on GPUs {TRAIN_GPUS}; "
          f"early kill {'ON' if KILL_CONFIRM else 'OFF'} (killed runs are never evidence).",
          flush=True)
    for s in seeds:
        confirm_run(t, s, a, master_m, hooks)
    reconcile_confirms(t, a.hyp, a.diagnosis, sig)
    print(promote.promotion_rule())


# ============================== analyze / diagnose / summary / status / new / smoke / hyp ==============================
def run_analysis(target, ckpt="state.pt", images=5000, extra=()):
    """Run harness-owned analyze.py on CPU; return (run_dir, report_dict, saved_path)."""
    if target == "master":
        run, code = MASTER / "run", MASTER
    elif re.fullmatch(r"\d+", target):
        code = ROOT / f"exp_{target}"
        runs = sorted((code / "runs").glob("*"), key=lambda p: p.stat().st_mtime)
        if not runs:
            sys.exit(f"exp_{target} has no full run; pass a run dir instead")
        run = runs[-1]
    else:
        run = Path(target)
        run = run if run.is_absolute() else ROOT / run
        m = read_json(run / "metrics.json") or {}
        code = Path(m.get("code_dir", MASTER))
        if not code.exists():
            print(f"(code folder {code} is gone; using master's code)")
            code = MASTER
    if not (run / ckpt).exists():
        sys.exit(f"{run / ckpt} not found")
    restore_owned(code)
    p = subprocess.run([sys.executable, "analyze.py", str(run), "--ckpt", ckpt,
                        "--images", str(images), *extra],
                       cwd=code, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                       capture_output=True, text=True, timeout=1800)
    if p.returncode != 0:
        print(p.stderr[-3000:])
        sys.exit("analyze failed")
    out = ANALYSIS / (re.sub(r"[^\w.-]", "_",
                             str(run.relative_to(ROOT) if run.is_relative_to(ROOT)
                                 else run.name) + ".json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(p.stdout)
    try:
        rep = json.loads(p.stdout)
    except Exception:
        sys.exit("analyze produced invalid JSON")
    return run, rep, out


def cmd_analyze(argv):
    ap = argparse.ArgumentParser(prog="analyze")
    ap.add_argument("target", nargs="?", default="master")
    ap.add_argument("--ckpt", default="state.pt")
    ap.add_argument("--images", type=int, default=5000)
    ap.add_argument("--no-hessian", action="store_true")
    ap.add_argument("--no-trajectory", action="store_true")
    a = ap.parse_args(argv)
    extra = (["--no-hessian"] if a.no_hessian else []) + (
        ["--no-trajectory"] if a.no_trajectory else [])
    _, rep, out = run_analysis(a.target, a.ckpt, a.images, extra)
    print(json.dumps(rep, indent=1))
    print(f"(saved to {out}; run `lab diagnose {a.target}` for the Mechanism Card)")


def cmd_diagnose(argv):
    """MEASURE step: emit a compact, content-addressed Mechanism Card.

    Every scientific cycle starts here. The card's D# must be cited by
    `lab hyp new`, `belief.py new`, `lab probe`, and `lab confirm`.
    """
    ap = argparse.ArgumentParser(prog="diagnose")
    ap.add_argument("target", nargs="?", default="master")
    ap.add_argument("--ckpt", default="state.pt")
    ap.add_argument("--images", type=int, default=5000)
    ap.add_argument("--no-hessian", action="store_true")
    ap.add_argument("--no-trajectory", action="store_true")
    a = ap.parse_args(argv)
    extra = (["--no-hessian"] if a.no_hessian else []) + (
        ["--no-trajectory"] if a.no_trajectory else [])
    run, rep, out = run_analysis(a.target, a.ckpt, a.images, extra)
    label = str(run.relative_to(ROOT) if run.is_relative_to(ROOT) else run.name)
    cid, card = diagnose.build_card(rep, label)
    DIAGNOSTICS.mkdir(parents=True, exist_ok=True)
    (DIAGNOSTICS / f"{cid}.json").write_text(json.dumps(card, indent=1))
    if not (ledger_tail(1) and ledger_tail(1)[0].get("kind") == "diagnosis"
            and ledger_tail(1)[0].get("id") == cid and ledger_tail(1)[0].get("run") == label):
        ledger({"kind": "diagnosis", "id": cid, "run": label,
                "card_hash": card["card_hash"],
                "metrics": card["metrics"],
                "mechanisms": [r["id"] for r in card["ranked"]]})
    print(card["text"])
    print(f"\n(full report: {out}; card: {DIAGNOSTICS / (cid + '.json')})")
    print("Next: state >=2 competing explanations, then `lab hyp new \"claim\" --diagnosis "
          + cid + "` and `python3 belief.py new ... --diagnosis " + cid + "` BEFORE testing.")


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
    if k == "diagnosis":
        return (f"diagnosis {rec.get('id')} on {rec.get('run')}: "
                f"mechanisms {rec.get('mechanisms')}, "
                f"slope5={rec.get('metrics', {}).get('val_slope_last5')}, "
                f"ece={rec.get('metrics', {}).get('ece')}")
    if k == "confirm_summary":
        return (f"confirm gate exp_{rec.get('target')} ({rec.get('hook_sig')}, "
                f"{len(rec.get('seeds', []))} seeds): mean Δ {rec.get('mean_delta')} "
                f"vs thr {rec.get('threshold')}, Δgap {rec.get('d_gap')} "
                f"-> {'PASS' if rec.get('passes') else 'FAIL'}")
    if k == "calibration":
        return (f"calibration {rec.get('scope')}: " +
                (f"floor ±{rec.get('floor')} ({rec.get('calibration')}, {rec.get('hook_sig')})"
                 if rec.get("scope") == "probe" else
                 f"sigma {rec.get('full_run_sigma')} over {rec.get('seeds')} master seeds"))
    if k == "session_done":
        return f"SESSION DONE: {rec.get('why')}"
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
          f"(last 3 ep) | code {code_hash(MASTER)} | train {train_hash()}")
    print(f"state: {STATE} | ledger: {LEDGER} | hypotheses: {HYP} | beliefs: {BELIEFS}")
    cards = sorted(DIAGNOSTICS.glob("*.json")) if DIAGNOSTICS.is_dir() else []
    print(f"diagnosis: `lab diagnose` emits a Mechanism Card (D#); {len(cards)} card(s) so far"
          + (f"; latest {cards[-1].stem}" if cards else " — START HERE"))
    cals = n.get("calibrations") or {}
    if cals:
        print("probe calibrations: " + ", ".join(
            f"{k}: ±{v.get('floor')} ({v.get('n_samples')} null seeds)" for k, v in sorted(cals.items())))
    else:
        print(f"probe calibrations: none yet; run `lab noise --from 20 --epochs 5` "
              f"(and `lab noise --from 30 --epochs 10` before branching at 30)")
    refs = len((n.get("full_run_refs") or {}).get("final_val_acc", []))
    print(f"full-run sigma: {full_run_sigma():.3f} ({refs} master reference seeds; "
          + ("run `lab calibrate` for a measured sigma" if refs < 3 else "measured")
          + f"), tests since reset {tests_since_reset()}, 2-seed promotion threshold "
          f"{full_run_threshold()}; gap may widen at most +{GAP_TOL}")
    print(f"hooks: {', '.join(HOOK_KEYS)} (`--hook KEY=VALUE`), adopted by master: "
          f"{master_hooks() or 'none'}; unfrozen: {sorted(unfrozen()) or 'none'}; "
          f"confirm seeds >={MIN_CONFIRM_SEEDS} always; early kill "
          f"{'ON' if KILL_CONFIRM else 'OFF'} for confirm")
    print("commands: diagnose -> hyp new --diagnosis D# -> belief.py new --diagnosis D# -> "
          "probe/confirm --diagnosis D# --hyp H# -> promote; `lab done` / `lab resume` for STOP")
    if session_done():
        print("SESSION DONE: STOP is set (durable); operator clears with `lab resume`")
    if dl:
        print(f"time left: {(dl - time.time()) / 3600:.2f} h")
    print(f"expected: probe ~2 min, full run ~{full_run_minutes():.1f} min per seed "
          f"(confirm runs {MIN_CONFIRM_SEEDS} seeds) (GPUs {TRAIN_GPUS})")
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
    # FIX 3 — surface unprobed exps before the agent creates another one.
    unprobed = unprobed_exps()
    if unprobed:
        print(f"UNPROBED experiments (differ from master, never probed): {unprobed}")
        for x in unprobed:
            w = ROOT / x / "WHY.txt"
            if w.exists():
                print(f"  {x}: {w.read_text().strip()[:100]}")
    lines = LEDGER.read_text().splitlines()[-15:] if LEDGER.exists() else []
    print("recent experiments:" if lines else "no experiments yet")
    for line in lines:
        try:
            print("  " + summarize(json.loads(line)))
        except Exception:
            pass
    if NEXT.exists():
        print("NEXT.md says: " + NEXT.read_text().strip()[:200])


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
    j = Job(f"smoke exp_{t}", d, out,
            {"HARNESS_SEED": "0", "HARNESS_STOP_EPOCH": "2", **hook_env()})
    run_jobs([j])
    m = read_json(out / "metrics.json") or {}
    va = m.get("val_acc")
    ok = j.rc == 0 and va is not None and va > 3.0
    print(f"\nsmoke {'PASS' if ok else 'FAIL'}: rc={j.rc} val_acc={va} (need >3.0)")
    sys.exit(0 if ok else 1)


def cmd_hyp(argv):
    if not argv:
        sys.exit("usage: hyp new \"claim\" --diagnosis D# | "
                 "hyp set H# --status open|confirmed|refuted|inconclusive [--ledger ID ...]")
    hs = read_json(HYP) or []
    if argv[0] == "new":
        ap = argparse.ArgumentParser(prog="hyp new")
        ap.add_argument("claim", nargs="+")
        ap.add_argument("--diagnosis", required=True, help="Mechanism Card id (D#)")
        a = ap.parse_args(argv[1:])
        claim = " ".join(a.claim).strip()
        if not diagnosis_card(a.diagnosis):
            sys.exit(f"--diagnosis {a.diagnosis} is not a Mechanism Card "
                     "(run `lab diagnose` first)")
        n = 1
        while any(h.get("id") == f"H{n}" for h in hs):
            n += 1
        hid = f"H{n}"
        hs.append({"id": hid, "claim": claim, "status": "open", "ledger": [],
                   "diagnosis": a.diagnosis, "created": int(time.time())})
        HYP.write_text(json.dumps(hs, indent=1))
        print(hid)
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
                if a.status in ("confirmed", "refuted"):
                    led = list(dict.fromkeys(h.get("ledger", []) + a.ledger))
                    ev = [r for r in ledger_tail(2000)
                          if r.get("hyp") == a.id and r.get("kind") in ("probe", "confirm", "confirm_summary")]
                    if not led and not ev:
                        sys.exit(f"REFUSED: cannot set {a.id} -> {a.status} with no linked "
                                 "probe/confirm evidence (see hypotheses.json[].ledger)")
                    killed = [r for r in ev if r.get("status") == "killed"]
                    if killed:
                        sys.exit(f"REFUSED: {a.id} has {len(killed)} killed run(s); "
                                 "a killed run cannot refute a mechanism")
                    if any(r.get("kind") == "confirm" and r.get("status") == "done" for r in ev):
                        cf = [r for r in ev if r.get("kind") == "confirm" and r.get("status") == "done"]
                        if len({r.get("hook_sig", "plain") for r in cf}) == 1 and len(cf) < MIN_CONFIRM_SEEDS:
                            sys.exit(f"REFUSED: {a.id} has only {len(cf)} completed confirm seed(s); "
                                     f"need >= {MIN_CONFIRM_SEEDS} before {a.status}")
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
        hooks = started.get("hooks") or {}
        sig = hook_signature(effective_hooks(hooks))
        floor = noise_floor(from_f, epochs, sig)
        if floor is None:
            continue
        deltas, dgaps = [], []
        for s in seeds:
            cand_out = pd / f"{name}_s{s}_{sig}"
            if not (cand_out / "metrics.json").exists():
                cand_out = pd / f"{name}_s{s}"      # legacy path
            if not (cand_out / "metrics.json").exists():
                continue
            ctrl_out = ROOT / "controls" / f"{control_key(from_f, epochs)}_s{s}_{sig}"
            rows = compare(ctrl_out, cand_out)
            if rows:
                deltas.append(last3(rows))
                dgaps.append(last3(rows, "d_gap"))
        if not deltas:
            continue
        d_mean = statistics.mean(deltas)
        dgap_mean = statistics.mean(dgaps)
        v = verdict(d_mean, floor / len(deltas) ** 0.5, dgap_mean)
        rec = dict(started)
        rec.pop("ts", None)
        rec.update({"kind": "probe", "status": "ok_recovered",
                    "d_val_acc_last3": round(d_mean, 2),
                    "d_gap_last3": round(dgap_mean, 2),
                    "gap_ok": dgap_mean <= GAP_TOL,
                    "verdict": v + " (recovered from disk)"})
        ledger(rec)
        link_hyp(rec.get("hyp"), rec.get("id"))
        print(f"  reconciled orphan probe {pid}: Δval {d_mean:+.2f}, Δgap {dgap_mean:+.2f}, "
              f"{len(deltas)}/{len(seeds)} seeds", flush=True)


# ============================== session-done commands ==============================
def cmd_done(argv):
    why = " ".join(argv).strip() or "research question closed"
    mark_done(why)
    print(f"STOP written durably ({DONE}, {ROOT / 'STOP'}): {why}")
    print("An operator clears it with `lab resume`.")


def cmd_resume(argv):
    clear_done()
    print("durable STOP cleared; session may run again")


# ============================== COMMANDS ==============================
COMMANDS = {
    "status": cmd_status,
    "summary": cmd_summary,
    "new": cmd_new,
    "smoke": cmd_smoke,
    "analyze": cmd_analyze,
    "diagnose": cmd_diagnose,
    "probe": cmd_probe,
    "noise": cmd_noise,
    "calibrate": cmd_calibrate,
    "confirm": cmd_confirm,
    "promote": promote.cmd_promote,
    "hyp": cmd_hyp,
    "tail": cmd_tail,
    "kill": cmd_kill,
    "wait": cmd_wait,
    "diff": cmd_diff,
    "compare": cmd_compare,
    "done": cmd_done,
    "resume": cmd_resume,
}
