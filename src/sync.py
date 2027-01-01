"""GitHub sync — curated push/pull of durable state.

Push:  metadata + conversation history + master checkpoints + lab code/metrics.
Skip:  llama binaries, llama.cpp tree, model, CIFAR, non-master checkpoints.

The repo root is ScientificLLM/. Runtime/** is excluded in .gitignore;
this module force-adds the curated files. `pull_state` restores state so
the next session skips baseline/noise retraining and resumes the conversation.
"""

import os, shutil, subprocess, time
from fnmatch import fnmatch
from pathlib import Path

GIT = shutil.which("git") or "git"
REMOTE = os.environ.get("GITHUB_REMOTE", "")
BRANCH = os.environ.get("GITHUB_BRANCH", "main")

# Resolved relative to the repo (see utils.py)
REPO = Path(__file__).resolve().parent.parent   # ScientificLLM/


# ---- what to force-add (paths relative to REPO)

INCLUDE_FILES = [
    # --- durable metadata
    "Runtime/lab/facts.md",
    "Runtime/lab/memory.md",
    "Runtime/lab/MEMORY_DIGEST.md",
    "Runtime/lab/NEXT.md",
    "Runtime/lab/CODE_MAP.md",
    "Runtime/lab/CLAUDE.md",
    # --- master code + baseline (the ONLY checkpoints we push)
    "Runtime/lab/master/config.py",
    "Runtime/lab/master/model.py",
    "Runtime/lab/master/engine.py",
    "Runtime/lab/master/data.py",
    "Runtime/lab/master/train.py",
    "Runtime/lab/master/analyze.py",
    "Runtime/lab/master/run/metrics.json",
    "Runtime/lab/master/run/dynamics.jsonl",
    "Runtime/lab/master/run/CODE_HASH",
    "Runtime/lab/master/run/state.pt",
    "Runtime/lab/master/run/ckpt_ep20.pt",
    "Runtime/lab/master/run/ckpt_ep30.pt",
    # --- agent state
    "Runtime/agent_state/ledger.jsonl",
    "Runtime/agent_state/hypotheses.json",
    "Runtime/agent_state/beliefs.json",
    "Runtime/agent_state/noise.json",
    "Runtime/agent_state/deadline.json",
    "Runtime/agent_state/harness.json",
    "Runtime/agent_state/session.json",
    "Runtime/agent_state/analysis/master_run.json",
    # --- v2 learned state: the "weights" that MUST persist across sessions, or
    # the context-as-model design is silently broken (K reset to empty, grounded
    # hypotheses cite missing findings, the hand-off trajectory is lost).
    "Runtime/agent_state/knowledge.json",      # K — the canonical knowledge state
    "Runtime/agent_state/findings.json",       # findings hypotheses are grounded in
    "Runtime/lab/theory.md",                   # rendered view of K
    "Runtime/agent_state/trajectory.jsonl",    # the 12h hand-off log
    "Runtime/agent_state/harness_issues.jsonl",  # recorded harness bugs
    "Runtime/agent_state/unfrozen.json",       # operator-approved knob unfreezes
]

INCLUDE_GLOBS = [
    # per-exp code + WHY
    "Runtime/lab/exp_*/config.py",
    "Runtime/lab/exp_*/model.py",
    "Runtime/lab/exp_*/engine.py",
    "Runtime/lab/exp_*/data.py",
    "Runtime/lab/exp_*/WHY.txt",
    # per-run metrics only — no .pt
    "Runtime/lab/exp_*/runs/*/metrics.json",
    "Runtime/lab/exp_*/runs/*/CODE_HASH",
    "Runtime/lab/exp_*/runs/*/KILLED",
    # per-probe diff + metrics only
    "Runtime/lab/probes/*/code.diff",
    "Runtime/lab/probes/*/*/metrics.json",
    "Runtime/lab/probes/*/*/CODE_HASH",
    # controls + noise (metrics only)
    "Runtime/lab/controls/*/metrics.json",
    "Runtime/lab/controls/*/CODE_HASH",
    "Runtime/lab/noise/*/metrics.json",
    "Runtime/lab/noise/*/CODE_HASH",
    # diagnostic scripts (the MEASURE step of the cycle) + their JSON output
    "Runtime/lab/analysis/*.py",
    "Runtime/agent_state/analysis/*.json",
    # THE CONVERSATION — what `claude-code --resume <sid>` reads
    "Runtime/claude-qwen/claude-config/projects/**/*",
    # Autohar aditional metadata
    "Runtime/agent_state/episodes/*.json"

]

# Belt-and-suspenders: even if a glob expands too far, these are dropped.
EXCLUDE_GLOBS = [
    "Runtime/lab/probes/**/*.pt",
    "Runtime/lab/controls/**/*.pt",
    "Runtime/lab/noise/**/*.pt",
    "Runtime/lab/exp_*/runs/**/*.pt",
    "Runtime/claude-qwen/llama.cpp/**",
    "Runtime/claude-qwen/bin/**",
    "Runtime/claude-qwen/llama-server.log",
    "Runtime/agent_state/claude.jsonl",
]


def _run(*args, cwd=REPO):
    return subprocess.run([GIT, *args], cwd=cwd, capture_output=True, text=True)


def _remote_url():
    if not REMOTE:
        return None
    if "@" in REMOTE and REMOTE.startswith("https://"):
        return REMOTE
    token = os.environ.get("GITHUB_TOKEN", "")
    return REMOTE.replace("https://", f"https://{token}@") if token else REMOTE


def ensure_repo():
    """Init git repo if needed, configure remote. Idempotent."""
    url = _remote_url()
    if not url:
        print("  sync: GITHUB_REMOTE unset; sync disabled", flush=True)
        return False
    if not (REPO / ".git").exists():
        _run("init", "-q")
        _run("remote", "add", "origin", url)
        print(f"  sync: initialised repo in {REPO}", flush=True)
    else:
        _run("remote", "set-url", "origin", url)

    # Always set identity: a cloned repo (setup_claude_qwen.sh) has none,
    # and `git commit` fails with "Author identity unknown".
    _run("config", "user.email", "harness@local")
    _run("config", "user.name", "harness")
    return True


def pull_state():
    """Restore state from origin/<branch>. Safe on empty/first-time repos."""
    if not (REPO / ".git").exists() or not _remote_url():
        return False
    if _run("fetch", "origin").returncode != 0:
        print("  sync: fetch failed (empty remote?)", flush=True)
        return False
    if _run("rev-parse", "--verify", f"origin/{BRANCH}").returncode != 0:
        print(f"  sync: origin/{BRANCH} not found (first push)", flush=True)
        return False
    _run("checkout", "-B", BRANCH, "--track", f"origin/{BRANCH}")
    _run("reset", "--hard", f"origin/{BRANCH}")
    print(f"  sync: pulled state from origin/{BRANCH}", flush=True)
    return True


def _excluded(rel):
    return any(fnmatch(rel, pat) for pat in EXCLUDE_GLOBS)


def push_state(reason="round"):
    """Stage the curated set, commit if anything changed, push.
    Small delta on steady-state rounds. Large only on first push / promotion."""
    if not (REPO / ".git").exists() or not _remote_url():
        return False
    try:
        _run("reset")                                  # unstage everything
        for rel in INCLUDE_FILES:
            if (REPO / rel).exists() and not _excluded(rel):
                _run("add", "-f", rel)                 # -f: bypass Runtime/** + *.pt
        for pat in INCLUDE_GLOBS:
            for f in REPO.glob(pat):
                if not f.is_file():
                    continue
                rel = str(f.relative_to(REPO))
                if not _excluded(rel):
                    _run("add", "-f", rel)

        diff = _run("diff", "--cached", "--name-only")
        if not diff.stdout.strip():
            return False
        msg = f"harness: {reason} @ {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}"
        c = _run("commit", "-q", "-m", msg)
        if c.returncode != 0:
            print(f"  sync: commit failed: {c.stderr[:300]}", flush=True)
            return False
        p = _run("push", "origin", BRANCH)
        if p.returncode != 0:
            print(f"  sync: push failed: {p.stderr[:300]}", flush=True)
            return False
        n = len(diff.stdout.strip().splitlines())
        print(f"  sync: pushed {n} file(s) ({reason})", flush=True)
        return True
    except Exception as exc:
        print(f"  sync: push error: {exc}", flush=True)
        return False
