"""Harness main: setup, session loop, main() and the CLI dispatcher."""

import json, os, shutil, sys, time
from pathlib import Path
import sync
import prompt
from utils import *
from claude import claude_cmd, run_claude
from tools import Job, run_jobs, reconcile_probes, measure_noise, COMMANDS


# ============================== setup ==============================
def ensure_master():
    if MASTER.exists() and not (MASTER / "data.py").exists():
        old = Path("/tmp") / f"lab_old_{int(time.time())}"
        shutil.move(str(ROOT), str(old))
        print(f"old lab layout moved to {old} (outside the working folder)")
    ROOT.mkdir(parents=True, exist_ok=True)
    if not MASTER.exists():
        MASTER.mkdir(parents=True)
        for f in EDITABLE:
            src = MASTER_SRC / f                    # lol-baseline/, not SRC
            if src.exists():
                shutil.copy(src, MASTER / f)
    restore_owned(MASTER)
    CODE_MAP.write_text(gen_code_map(MASTER))


def ensure_state_symlink():
    """FIX 2 — the agent's cwd is ROOT, but STATE is its sibling. A symlink
    makes 'agent_state/ledger.jsonl' work as a relative path."""
    link = ROOT / "agent_state"
    if link.exists() or link.is_symlink():
        return
    try:
        link.symlink_to(STATE)
    except OSError as exc:
        print(f"  could not symlink {link} -> {STATE}: {exc}", flush=True)


def reset_if_harness_changed():
    hh = harness_hash()
    old = (read_json(HARNESS_STAMP) or {}).get("hash")
    if old == hh:
        return
    stale = [p for p in (MASTER / "run", ROOT / "controls", ROOT / "noise") if p.exists()]
    if stale or NOISE_FILE.exists():
        dst = Path("/tmp") / f"stale_runs_{int(time.time())}"
        dst.mkdir(parents=True)
        for p in stale:
            shutil.move(str(p), str(dst / p.name))
        if NOISE_FILE.exists():
            shutil.move(str(NOISE_FILE), str(dst / "noise.json"))
        ledger({"kind": "reset",
                "why": f"harness changed ({old} -> {hh}, GPUs {TRAIN_GPUS}): "
                       f"baseline, controls and noise floor re-measured"})
        print(f"harness changed: old baseline, controls and noise floor moved to {dst}",
              flush=True)
    HARNESS_STAMP.write_text(json.dumps({"hash": hh, "gpus": TRAIN_GPUS}))


def ensure_baseline():
    m = read_json(MASTER / "run" / "metrics.json")
    if m and m.get("epochs_done") == EPOCHS and (MASTER / "run" / "ckpt_ep20.pt").exists():
        return
    print(f"Measuring the baseline: full runs of master on GPUs {TRAIN_GPUS} "
          f"(seed 0, then seed 1 for full-run noise)...", flush=True)
    jobs = [Job("baseline seed 0", MASTER, MASTER / "run", {"HARNESS_SEED": "0"}),
            Job("baseline seed 1", MASTER, ROOT / "noise" / "full_s1", {"HARNESS_SEED": "1"})]
    run_jobs(jobs)
    if jobs[0].rc != 0:
        sys.exit(f"baseline failed, see {MASTER / 'run' / 'train.log'}")
    if jobs[1].rc == 0:
        a, b = read_json(jobs[0].out / "metrics.json"), read_json(jobs[1].out / "metrics.json")
        n = read_json(NOISE_FILE) or {}
        n["full_run_seed_delta"] = round(b["final_val_acc"] - a["final_val_acc"], 2)
        NOISE_FILE.write_text(json.dumps(n, indent=1))


def ensure_noise():
    if noise_floor() is None:
        measure_noise(20, 5)


def init_memory():
    mem = ROOT / "memory.md"
    if mem.exists():
        return
    text = ("# Memory\nNumbers live in agent_state/ledger.jsonl; cite them here.\n\n"
            "## Mechanisms (hypothesis -> evidence -> status)\n\n## Ruled out\n\n## Next\n")
    if list(Path("/tmp").glob("lab_old_*/memory.md")):
        text += ("\n## Earlier session\nOld memory has been archived outside the working folder "
                 "and scrubbed of test numbers. Do not read it.\n")
    mem.write_text(text)


def ensure_lab_wrapper():
    script = f"#!/bin/sh\nexec {sys.executable} {SELF} \"$@\"\n"
    for d in (Path("/usr/local/bin"), KEEP_BIN, W / "bin"):
        try:
            d.mkdir(parents=True, exist_ok=True)
            lab = d / "lab"
            lab.write_text(script)
            lab.chmod(0o755)
            print(f"  lab wrapper at {lab}", flush=True)
            return
        except OSError:
            continue
    print("  WARNING: could not install lab wrapper", flush=True)


# ============================== session-loop helpers ==============================
def ensure_llama_ready(deadline):
    """Called at top of every round: wait for orphan training, clear stale lock,
    restart llama if dead."""
    if training_active():
        print("  training still active from a killed round; waiting for it to finish...",
              flush=True)
        while training_active() and time.time() < deadline - 300:
            time.sleep(10)
    if GPU_BUSY.exists() and not training_active():
        print("  clearing stale GPU_BUSY", flush=True)
        GPU_BUSY.unlink(missing_ok=True)
    if not pids():
        print("  llama-server not running; starting", flush=True)
        try:
            start()
        except Exception as exc:
            print(f"  llama start failed: {exc}", flush=True)


def write_settings():
    settings = STATE / "settings.json"
    ms = "10800000"
    code_files = [W / f for f in HARNESS_FILES]
    deny = ["Read(**/dynamics.jsonl)",
            "Read(**/.sealed/**)",
            "Read(**/analysis/master_run.json)",
            "Read(**/lab_old_*/**)",
            "Read(**/__pycache__/**)",
            "Edit(**/train.py)", "Edit(**/analyze.py)",
            f"Edit({SRC}/**)",
            "Edit(**/.sealed/**)", "Write(**/.sealed/**)"]
    for p in code_files:
        deny += [f"Read({p})", f"Edit({p})", f"Write({p})"]
    settings.write_text(json.dumps({
        "env": {
            "BASH_DEFAULT_TIMEOUT_MS": ms,
            "BASH_MAX_TIMEOUT_MS": ms,
            "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_AUTO_COMPACT": "1",
            "MAX_THINKING_TOKENS": "4000",
        },
        "permissions": {"deny": deny},
    }))
    return settings


# ============================== session loop ==============================
def session_loop(deadline, settings):
    """One iteration = one Claude process ("round").

    N_ROUNDS_BEFORE_RESET == -1: single session, never reset, no per-round caps.
    N_ROUNDS_BEFORE_RESET == N >= 1: capped rounds; FIX 4 — the conversation is
    resumed past N rounds as long as rounds are productive. It resets only when
    a round went stale, produced no turns, or context is near the window.
    """
    n, single = N_ROUNDS_BEFORE_RESET, single_session()
    max_turns = SESSION_MAX_TURNS if single else ROUND_TURNS
    max_tools = None if single else ROUND_TOOLS
    wall_s = None if single else ROUND_WALL_S
    stale = rnd = window = 0
    sid = None
    last_res = None
    while (time.time() < deadline - 600 and stale < ROUND_MAX_STALE
           and not (ROOT / "STOP").exists()):
        ensure_llama_ready(deadline)
        reconcile_probes()
        if sid and not single and window >= n:
            reset_reason = None
            if stale > 0:
                reset_reason = f"stale={stale}"
            elif last_res is not None and last_res.turns == 0:
                reset_reason = "empty resume"
            elif last_res is not None and last_res.last_ctx > CTX_RESET_THRESHOLD:
                reset_reason = f"ctx={last_res.last_ctx}>{CTX_RESET_THRESHOLD}"
            if reset_reason:
                print(f"  conversation reset after {window} round(s) ({reset_reason})", flush=True)
                sid = _load_sid()
                if sid:
                    print(f"  resuming session {sid[:8]}…", flush=True)
                window = 0
            elif last_res is not None:
                print(f"  keeping conversation warm past {window} rounds "
                      f"(last turns={last_res.turns}, ctx={last_res.last_ctx})", flush=True)
        if sid is None:
            window = 0
        rnd += 1
        window += 1
        resuming = sid is not None
        before = progress_mark()
        brief = prompt.build_brief(deadline, rnd, window, resuming)
        print(f"\n===== round {rnd} ({'resuming' if resuming else 'fresh'} conversation, "
              f"round {window}/{'∞' if single else n} of it, stale={stale}) =====", flush=True)
        res = run_claude(claude_cmd(brief, settings, sid, max_turns), deadline,
                         max_tools=max_tools, wall_s=wall_s)
        if resuming and res.turns == 0:
            print("  resume produced no turns; next round starts a fresh conversation",
                  flush=True)
            sid = None
        else:
            if res.session_id and res.session_id != sid:
                sid = res.session_id
                _save_sid(sid)
        changed = progress_mark() != before
        stale = 0 if changed else stale + 1
        print(f"claude exited rc={res.rc} subtype={res.subtype or '-'} turns={res.turns} "
              f"changed={changed} stale={stale}", flush=True)
        last_res = res
        if changed:
            _push_safe(reason=f"round_{rnd}")
    print("session finished", flush=True)


# ============================== main ==============================
def main():
    n = N_ROUNDS_BEFORE_RESET
    if n == 0 or n < -1:
        sys.exit("HARNESS_N_ROUNDS_BEFORE_RESET must be -1 (one long session) or >= 1")
    deadline = time.time() + HOURS * 3600
    STATE.mkdir(parents=True, exist_ok=True)
    if not HYP.exists():
        HYP.write_text("[]\n")
    if not LEDGER.exists():
        LEDGER.write_text("")
    if not FACTS.exists():
        FACTS.write_text("# Facts\n")
    SEALED.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(SEALED.parent, 0o700)
    except OSError:
        pass
    (STATE / "deadline.json").write_text(json.dumps({"deadline": deadline}))

    # Pull durable state BEFORE ensure_master / ensure_baseline so they see it
    # and skip 24 min of baseline retraining + 12 min of noise measurement.
    try:
        sync.ensure_repo()
        sync.pull_state()
    except Exception as exc:
        print(f"  initial sync failed: {exc}", flush=True)

    ensure_master()
    ensure_state_symlink()       # FIX 2
    seal_existing()
    reset_if_harness_changed()
    ensure_lab_wrapper()
    fz = frozen_values(MASTER / "config.py")
    print("frozen this session: " + ", ".join(f"{k}={v!r}" for k, v in fz.items()), flush=True)
    print(f"training GPUs: {TRAIN_GPUS} (one job at a time, DDP when more than one)", flush=True)
    print("session mode: " + ("ONE long session, never reset (NRoundsBeforeReset=-1)" if n == -1
          else f"capped rounds ({ROUND_TOOLS} tools/{ROUND_TURNS} turns/"
               f"{ROUND_WALL_S // 60} min), conversation reset every {n} round(s) — "
               f"unless productive"), flush=True)

    settings = write_settings()
    if not LAUNCHER.exists():
        run_setup()
    capture()
    start()

    ensure_baseline()
    ensure_noise()
    init_memory()
    (ROOT / "STOP").unlink(missing_ok=True)
    (SLOTS / "agent.bin").unlink(missing_ok=True)

    (ROOT / "CLAUDE.md").write_text(prompt.build_manual())
    try:
        session_loop(deadline, settings)
    finally:
        stop()
        report_test()
        _push_safe(reason="session_end")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] not in COMMANDS:
            sys.exit(f"unknown command {sys.argv[1]!r}; one of: {', '.join(COMMANDS)}")
        COMMANDS[sys.argv[1]](sys.argv[2:])
    elif os.environ.get("HARNESS_IN_SESSION"):
        sys.exit("REFUSED: a session is already running. Give a command: "
                 + ", ".join(COMMANDS))
    else:
        main()
