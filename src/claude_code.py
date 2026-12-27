"""Claude Code engine: multi-round session with conversation resume."""
import json, os, subprocess, sys, threading, time
from pathlib import Path
from types import SimpleNamespace
import prompt
import sync
from utils import *
from profiler import Profiler, make_view, pump
from tools import (Job, run_jobs, reconcile_probes, reconcile_confirms,
                   measure_noise, COMMANDS)

from bootstrap import (ensure_master, ensure_baseline, ensure_noise, init_memory,
                   ensure_lab_wrapper, ensure_belief_script,
                   reset_if_harness_changed, ensure_state_symlink)

# Ledger record kinds that count as substantive scientific progress.
# Creating an exp dir (`new`) and doc edits do NOT count.
EXP_KINDS = SUBSTANTIVE_KINDS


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
                         env=dict(os.environ, HARNESS_IN_SESSION="1"))
    timer = threading.Timer(max(1, deadline - time.time()), lambda: kill_tree(p.pid))
    timer.start()
    try:
        with open(STATE / "claude.jsonl", "a") as raw:
            killed_for = pump(p.stdout, prof, view, raw,
                              max_tools=max_tools, wall_s=wall_s,
                              max_ctx=CTX_RESET_THRESHOLD,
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
    """Deny only harness source edits and sealed paths.

    Diagnostic data (`master/run/dynamics.jsonl`, `agent_state/analysis/*.json`,
    `agent_state/diagnostics/*.json`) is INTENTIONALLY readable: diagnosis
    requires inspecting measurements, not guessing hyperparameters.
    """
    settings = STATE / "settings.json"
    ms = "10800000"
    deny = ["Read(**/.sealed/**)",
            "Read(**/lab_old_*/**)",
            "Read(**/__pycache__/**)",
            "Edit(**/train.py)", "Edit(**/analyze.py)",
            f"Edit({SRC}/**)",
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
            # llama-server is alive whenever the agent runs a command: CPU only.
            # `lab` training sets its own GPU list after stopping the server.
            "CUDA_VISIBLE_DEVICES": "",
            "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
            "MAX_THINKING_TOKENS": "8000",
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
    if not training_active() and not healthy():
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

    Progress is measured by `substantive_mark()` (diagnoses, probes, confirms,
    promotions, belief tests) — doc edits alone cap out after
    MAX_DOC_ONLY_ROUNDS and NO_EXP_STOP_ROUNDS consecutive non-substantive
    rounds end the loop. Before stopping on no-exp it waits for active training
    to finish, so the finally-block `kill --all` never hits a running job.
    """
    n, single = N_ROUNDS_BEFORE_RESET, single_session()
    max_turns = SESSION_MAX_TURNS if single else ROUND_TURNS
    max_tools = None if single else ROUND_TOOLS
    wall_s = None if single else ROUND_WALL_S
    stale = rnd = window = 0
    noexp = doc_only = 0
    last_exp = exp_mark()
    sid = load_sid()
    if sid:
        print(f"  resuming session {sid[:8]}…", flush=True)
    last_res = None
    while (time.time() < deadline - 600 and stale < ROUND_MAX_STALE
           and not session_done()):
        ensure_llama_ready(deadline)
        reconcile_probes()
        reconcile_confirms()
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
        before = substantive_mark()
        doc_before = doc_mark()
        brief = prompt.build_brief(deadline, rnd, window, resuming)
        print(f"\n===== round {rnd} ({'resuming' if resuming else 'fresh'} conversation, "
              f"round {window}/{'∞' if single else n} of it, stale={stale}, "
              f"noexp={noexp}) =====", flush=True)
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
        changed = substantive_mark() != before
        doc_changed = doc_mark() != doc_before
        # Too big to resume: drop it now, in single-session mode too.
        full = getattr(res, "last_ctx", 0) > CTX_RESET_THRESHOLD
        if full:
            print(f"  context {res.last_ctx}>{CTX_RESET_THRESHOLD}: "
                  "next round starts a fresh conversation", flush=True)
            sid = None
            window = 0
            (STATE / "session.json").unlink(missing_ok=True)
        stale = 0 if (changed or doc_changed or full) else stale + 1
        doc_only = doc_only + 1 if (not changed and doc_changed) else 0
        exp_now = exp_mark()
        if exp_now != last_exp or training_active() or full:
            noexp = 0
        else:
            noexp += 1
        last_exp = exp_now
        print(f"claude exited rc={res.rc} subtype={res.subtype or '-'} turns={res.turns} "
              f"changed={changed} doc_only={doc_only} stale={stale} noexp={noexp}", flush=True)
        last_res = res
        if changed or doc_changed:
            push_safe(reason=f"round_{rnd}")
        if doc_only >= MAX_DOC_ONLY_ROUNDS:
            print(f"  stopping: {doc_only} consecutive doc-only round(s) "
                  "(scientific progress, not documentation, is required)", flush=True)
            ledger({"kind": "doc_only_stop", "round": rnd, "doc_only": doc_only})
            break
        if noexp >= NO_EXP_STOP_ROUNDS:
            print(f"  stopping: {noexp} consecutive rounds with no substantive "
                  f"diagnosis/probe/confirm/belief/promote and no training active", flush=True)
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
    ensure_state_symlink()
    seal_existing()
    reset_if_harness_changed()
    ensure_lab_wrapper()
    ensure_belief_script()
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
    # Never delete STOP at session start: a durable "research question closed"
    # must survive new conversations. Clear it explicitly with `lab resume`.
    if session_done():
        print("STOP is set (durable); nothing to run. Operator: `lab resume`", flush=True)
        return
    (SLOTS / "agent.bin").unlink(missing_ok=True)

    (ROOT / "CLAUDE.md").write_text(prompt.build_manual())
    try:
        session_loop(deadline, settings)
    finally:
        try:
            subprocess.run([sys.executable, str(SRC / "harness.py"), "kill", "--all"],
                           cwd=ROOT, timeout=30)
        except Exception as exc:
            print(f"  kill --all failed: {exc}", flush=True)
        stop()
        report_test()
        push_safe(reason="session_end")
 
