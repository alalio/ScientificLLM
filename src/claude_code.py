"""Claude Code engine: multi-round session with conversation resume."""
import json, os, subprocess, sys, threading, time
from pathlib import Path
from types import SimpleNamespace
import prompt
import sync
from utils import *
from profiler import Profiler, make_view, pump
from tools import (Job, run_jobs, reconcile_probes, measure_noise, COMMANDS)

from bootstrap import (ensure_master, ensure_baseline, ensure_noise, init_memory,
                   ensure_lab_wrapper, ensure_belief_script, ensure_analysis_scripts,
                   reset_if_harness_changed, ensure_state_symlink)

# Ledger record kinds that count as "a new experiment happened" (launched or
# concluded). `new` (creating an exp dir) and doc edits do NOT count.
EXP_KINDS = {"probe_started", "probe", "confirm", "promote"}


def exp_mark():
    """Number of experiment records in the ledger.

    session_loop uses this to stop after NO_EXP_STOP_ROUNDS consecutive rounds
    with no new experiment, no matter how many docs the agent edits. Reads the
    module-global LEDGER so tests can point it at a temp file."""
    n = 0
    try:
        for line in LEDGER.read_text().splitlines():
            try:
                if json.loads(line).get("kind") in EXP_KINDS:
                    n += 1
            except Exception:
                continue
    except OSError:
        pass
    return n


# --- from old claude.py ---
def claude_cmd(brief, settings, session_id, max_turns):
    return ([str(LAUNCHER)] + (["--resume", session_id] if session_id else []) +
            ["-p", brief, "--settings", str(settings),
             "--append-system-prompt", prompt.build_system_prompt(),
             "--allowedTools", "Read,Write,Edit,Glob,Grep,Bash",
             "--max-turns", str(max_turns),
             "--verbose", "--output-format", "stream-json"])

def run_claude(cmd, deadline, max_tools=None, wall_s=None):
    """Run one Claude Code process to completion (or to a cap)."""
    view, prof = make_view(), Profiler(STATE / "train_times.jsonl")
    p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1, errors="replace",
                         env=dict(os.environ, HARNESS_IN_SESSION="1"),
                         start_new_session=True)   # own group: kill_tree must not hit the harness
    timer = threading.Timer(max(1, deadline - time.time()), lambda: kill_tree(p.pid))
    timer.start()
    try:
        with open(STATE / "claude.jsonl", "a") as raw:
            killed_for = pump(p.stdout, prof, view, raw,
                              max_tools=max_tools, wall_s=wall_s,
                              on_kill=lambda: kill_tree(p.pid))
        rc = p.wait()
        if killed_for:
            print(f"[round stopped: {killed_for}]", flush=True)
        return SimpleNamespace(rc=rc, killed_for=killed_for, turns=prof.turn,
                               session_id=prof.session_id, subtype=prof.result_subtype,
                               last_ctx=prof.last_ctx)
    finally:
        timer.cancel()
        if p.poll() is None:
            kill_tree(p.pid)
        try:
            view.finish()
        except Exception:
            pass


# --- from old harness.py ---

def write_settings():
    settings = STATE / "settings.json"
    ms = "10800000"
    deny = ["Read(**/dynamics.jsonl)",
            "Read(**/.sealed/**)",
            "Read(**/analysis/master_run.json)",
            "Read(**/lab_old_*/**)",
            "Read(**/__pycache__/**)",
            "Edit(**/train.py)", "Edit(**/analyze.py)",
            f"Edit({SRC}/**)",
            # harness source is read-only AND not worth reading: the agent can't
            # change it, and spelunking it (GPU scheduling, run_jobs, ...) burned
            # whole rounds and bloated context. Use `lab <cmd> --help` / CLAUDE.md.
            f"Read({SRC}/**)",
            "Edit(**/.sealed/**)", "Write(**/.sealed/**)"]
    code_files = [SRC / f for f in HARNESS_FILES]
    for p in code_files:
        deny += [f"Read({p})", f"Edit({p})", f"Write({p})"]
    settings.write_text(json.dumps({
        "env": {
            "BASH_DEFAULT_TIMEOUT_MS": ms,
            "BASH_MAX_TIMEOUT_MS": ms,
            "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_AUTO_COMPACT": "1",
            # GPU lab commands stop llama-server, so the agent must wait in the foreground
            "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
            "MAX_THINKING_TOKENS": "4000",
        },
        "permissions": {"deny": deny},
    }))
    return settings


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
        GPU_BUSY_JSON.unlink(missing_ok=True)
    if not healthy():
        print("  llama-server not running; starting", flush=True)
        try:
            start()
        except Exception as exc:
            print(f"  llama start failed: {exc}", flush=True)
            
# ============================== session loop ==============================
def session_loop(deadline, settings):
    """One iteration = one Claude process ("round").

    N_ROUNDS_BEFORE_RESET == -1: single session, never reset, no per-round caps.
    N_ROUNDS_BEFORE_RESET == N >= 1: capped rounds; FIX 4 — the conversation is
    resumed past N rounds as long as rounds are productive. It resets only when
    a round went stale, produced no turns, or context is near the window.

    The session also stops after NO_EXP_STOP_ROUNDS consecutive rounds with no
    new experiment (no probe/confirm/promote ledger record and no training
    active), even if every round edits docs — doc edits reset `stale` via
    progress_mark() but must not keep a dead session alive. Before stopping it
    waits for any active training to finish, so the finally-block `kill --all`
    never hits a running job.
    """
    n, single = N_ROUNDS_BEFORE_RESET, single_session()
    max_turns = SESSION_MAX_TURNS if single else ROUND_TURNS
    max_tools = None if single else ROUND_TOOLS
    wall_s = None if single else ROUND_WALL_S
    stale = rnd = window = 0
    noexp = 0
    cut_rounds = 0
    kprev, kstable = None, 0        # knowledge-convergence tracking
    last_exp = exp_mark()
    sid = load_sid()
    if sid:
        print(f"  resuming session {sid[:8]}…", flush=True)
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
                jlog({"event": "reset", "reason": reset_reason, "after_rounds": window})
                sid = None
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
        trajectory_round("start", rnd=rnd, window=window, resuming=resuming,
                         hours_left=round((deadline - time.time()) / 3600, 2))
        res = run_claude(claude_cmd(brief, settings, sid, max_turns), deadline,
                         max_tools=max_tools, wall_s=wall_s)
        if resuming and res.turns == 0:
            print("  resume produced no turns; next round starts a fresh conversation",
                  flush=True)
            sid = None
        else:
            if res.session_id and res.session_id != sid:
                sid = res.session_id
                save_sid(sid)
        # round ended by the context window: drop the conversation
        overflow = not res.killed_for and res.rc != 0 and res.last_ctx == 0
        cut = overflow or str(res.killed_for).startswith("ctx_cap")
        if cut:
            sid = None
            (STATE / "session.json").unlink(missing_ok=True)
        cut_rounds = cut_rounds + 1 if cut else 0
        changed = progress_mark() != before
        stale = 0 if changed else stale + 1
        exp_now = exp_mark()
        if exp_now != last_exp or training_active():
            noexp = 0
        elif not cut:
            noexp += 1
        last_exp = exp_now
        print(f"claude exited rc={res.rc} subtype={res.subtype or '-'} turns={res.turns} "
              f"changed={changed} stale={stale} noexp={noexp}", flush=True)
        kloss = None
        try:
            import knowledge
            kloss = knowledge.log_loss(knowledge.load(), rnd)   # append to the learning curve
            print(f"  knowledge: unexplained {kloss['unexplained']} | established "
                  f"{kloss['n_established']}/{kloss['n_mechanisms']} | churn {kloss['churn']}", flush=True)
        except Exception as exc:
            print(f"  knowledge loss update failed: {exc}", flush=True)
        trajectory_round("end", rnd=rnd, turns=res.turns, rc=res.rc,
                         changed=changed, stale=stale, noexp=noexp, knowledge_loss=kloss,
                         ctx=res.last_ctx, exp_count=exp_now, cut=cut, pushed=changed)
        # Convergence: once there is a mechanism and the loss has stalled with no
        # structural change (churn 0) for NO_EXP_STOP_ROUNDS rounds, learning is done.
        if kloss and kloss.get("n_mechanisms", 0) >= 1:
            if kloss["churn"] == 0 and kprev is not None and kloss["unexplained"] >= kprev - 1e-9:
                kstable += 1
            else:
                kstable = 0
            kprev = kloss["unexplained"]
        last_res = res
        if changed:
            push_safe(reason=f"round_{rnd}")
        if cut_rounds >= MAX_CUT_ROUNDS:
            print(f"  stopping: {cut_rounds} consecutive rounds cut by the context window",
                  flush=True)
            break
        if kstable >= NO_EXP_STOP_ROUNDS and not training_active():
            print(f"  stopping: knowledge converged — loss stalled at "
                  f"{kprev} with no structural change for {kstable} rounds", flush=True)
            ledger({"kind": "converged", "round": rnd, "unexplained": kprev, "stable": kstable})
            break
        if noexp >= NO_EXP_STOP_ROUNDS:
            print(f"  stopping: {noexp} consecutive rounds with no new experiment "
                  f"(no probe/confirm/promote ledger record, no training active)", flush=True)
            ledger({"kind": "no_exp_stop", "round": rnd, "noexp": noexp})
            while training_active() and time.time() < deadline - 60:
                print("  waiting for active training to finish before stopping...", flush=True)
                time.sleep(10)
            break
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
    SEALED.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(SEALED.parent, 0o700)
    except OSError:
        pass
    

    # Pull durable state BEFORE ensure_master / ensure_baseline so they see it
    # and skip 24 min of baseline retraining + 12 min of noise measurement.
    try:
        sync.ensure_repo()
        sync.pull_state()
    except Exception as exc:
        print(f"  initial sync failed: {exc}", flush=True)
    (STATE / "deadline.json").write_text(json.dumps({"deadline": deadline}))

    ensure_master()
    ensure_state_symlink()       # FIX 2
    seal_existing()
    #reset_if_harness_changed()
    ensure_lab_wrapper()
    ensure_belief_script()
    ensure_analysis_scripts()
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
    jlog({"event": "session_start", "engine": "claude-code", "hours": HOURS,
          "deadline": deadline, "master_final_val_acc":
          (read_json(MASTER / "run" / "metrics.json") or {}).get("final_val_acc"),
          "master_hash": code_hash(MASTER)})
    try:
        session_loop(deadline, settings)
    finally:
        jlog({"event": "session_end", "engine": "claude-code",
              "master_final_val_acc": (read_json(MASTER / "run" / "metrics.json") or {}).get("final_val_acc"),
              "master_hash": code_hash(MASTER)})
        try:
            subprocess.run([sys.executable, str(SRC / "harness.py"), "kill", "--all"],
                           cwd=ROOT, timeout=30)
        except Exception as exc:
            print(f"  kill --all failed: {exc}", flush=True)
        stop()
        report_test()
        push_safe(reason="session_end")
 
