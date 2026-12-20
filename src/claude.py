"""Claude Code invocation: build the CLI command and run one process."""

import os, subprocess, threading, time
from types import SimpleNamespace

import prompt
from utils import LAUNCHER, STATE, ROOT, kill_tree
from profiler import Profiler, make_view, pump


def claude_cmd(brief, settings, session_id, max_turns):
    """Build the full argv for one Claude Code process.

    --append-system-prompt carries the harness behavior block (FIX: behavior in
    the system prompt, not CLAUDE.md). --resume keeps the conversation warm.
    """
    return ([str(LAUNCHER)] + (["--resume", session_id] if session_id else []) +
            ["-p", brief,
             "--settings", str(settings),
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
