"""Harness entry: dispatches a lab command or runs the selected engine.

  python harness.py                 → run engine (HARNESS_ENGINE = claude-code | qwen)
  python harness.py <cmd> [args]    → run a lab command (status, probe, confirm, ...)

HARNESS_ENGINE=claude-code (default)  → src/claude_code.py: multi-round Claude Code CLI,
  per-round --resume, FIX 4 keeps a productive conversation warm.
HARNESS_ENGINE=qwen                   → src/qwen_engine.py: direct llama-server API,
  episodes (DECIDE/PREPARE/FINAL), 4 tools (bash/read/write/edit), facts.md + memory.md.

Everything else — lab commands, Runtime layout, sync, promotion, noise floor — is shared.
"""
import os, sys, traceback
from utils import HARNESS_ENGINE, log_harness_issue
from tools import COMMANDS


def run_command(name, rest):
    """Run a lab command, recording any uncaught exception as a harness issue.

    A command crashing is a harness bug, not an agent mistake. It used to vanish
    to stderr and the agent (correctly) assumed it could not touch the harness,
    so nothing got fixed. Now every crash is logged to harness_issues.jsonl and
    surfaced in `lab status`; the exception still propagates so behaviour is
    unchanged."""
    try:
        COMMANDS[name](rest)
    except SystemExit:
        raise                                   # argparse / explicit sys.exit: not a bug
    except Exception:
        tb = traceback.format_exc()
        log_harness_issue(f"lab {name} {' '.join(rest)}", tb)
        sys.stderr.write(tb + "\nHARNESS ISSUE recorded (see: lab issue show).\n")
        raise


def dispatch():
    if HARNESS_ENGINE == "qwen":
        from qwen_engine import main
        main()
    elif HARNESS_ENGINE == "claude-code":
        from claude_code import main
        main()
    else:
        sys.exit(f"unknown HARNESS_ENGINE={HARNESS_ENGINE!r}; use claude-code or qwen")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] not in COMMANDS:
            sys.exit(f"unknown command {sys.argv[1]!r}; one of: {', '.join(COMMANDS)}")
        run_command(sys.argv[1], sys.argv[2:])
    elif os.environ.get("HARNESS_IN_SESSION"):
        sys.exit("REFUSED: a session is already running. Give a command: "
                 + ", ".join(COMMANDS))
    else:
        dispatch()  