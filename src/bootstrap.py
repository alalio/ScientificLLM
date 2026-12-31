"""Shared setup: ensure master / baseline / noise / lab wrapper / state symlink.
Both engines call these before their main loop."""
import json, os, shutil, sys, time
from pathlib import Path

from utils import (
    W, REPO, SRC, MASTER, MASTER_SRC, ROOT, STATE, RUNTIME,
    LEDGER, HYP, NOISE_FILE, FACTS, NEXT, CODE_MAP, HARNESS_STAMP,
    SEALED, SLOTS, GPU_BUSY, EDITABLE, EPOCHS, TRAIN_GPUS, MEMORY_DIGEST,
    THEORY, FINDINGS,
    ledger, read_json, gen_code_map, restore_owned, harness_hash, seal_existing,
    noise_floor, training_active,
)
from tools import Job, run_jobs, measure_noise


def ensure_master():
    if MASTER.exists() and not (MASTER / "data.py").exists():
        old = Path("/tmp") / f"lab_old_{int(time.time())}"
        shutil.move(str(ROOT), str(old))
        print(f"old lab layout moved to {old}")
    ROOT.mkdir(parents=True, exist_ok=True)
    MASTER.mkdir(parents=True, exist_ok=True)
    for f in tuple(EDITABLE) + ("train.py", "analyze.py"):
        src = MASTER_SRC / f
        if src.exists() and not (MASTER / f).exists():
            shutil.copy(src, MASTER / f)
            print(f"  restored missing master/{f}", flush=True)
    restore_owned(MASTER)
    CODE_MAP.write_text(gen_code_map(MASTER))


def ensure_state_symlink():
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
        dst.mkdir(parents=True, exist_ok=True)
        for p in stale:
            shutil.move(str(p), str(dst / p.name))
        if NOISE_FILE.exists():
            shutil.move(str(NOISE_FILE), str(dst / "noise.json"))
        ledger({"kind": "reset",
                "why": f"harness changed ({old} -> {hh}, GPUs {TRAIN_GPUS})"})
        print(f"harness changed: old baseline/controls/noise moved to {dst}", flush=True)
    HARNESS_STAMP.write_text(json.dumps({"hash": hh, "gpus": TRAIN_GPUS}))


def ensure_baseline():
    m = read_json(MASTER / "run" / "metrics.json")
    if m and m.get("epochs_done") == EPOCHS and (MASTER / "run" / "ckpt_ep20.pt").exists():
        return
    print(f"Measuring the baseline (2 full runs on {TRAIN_GPUS})…", flush=True)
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
    """Seed facts.md (autohar's MEMORY.md), memory.md (append-only log), NEXT.md,
    and the MEMORY_DIGEST.md placeholder (rewritten by the session-start ritual)."""
    from prompt import build_qwen_memory_seed
    f = FACTS
    if not f.exists():
        f.write_text(build_qwen_memory_seed())
    m = ROOT / "memory.md"
    if not m.exists():
        m.write_text("# Experiment log (append-only)\n")
    n = ROOT / "NEXT.md"
    if not n.exists():
        n.write_text("# Next action\n(update each round)\n")
    if not MEMORY_DIGEST.exists():
        MEMORY_DIGEST.write_text(
            "# Memory digest — memory.md compressed at session start\n"
            "(placeholder; the first fresh conversation rewrites it: read the\n"
            "whole memory.md, compress it here, then read the other relevant\n"
            "data before starting work)\n")
    # v2: the causal model of the bottleneck — carried across resets, revised each
    # round. This is the object the episodic memory.md never held.
    if not THEORY.exists():
        THEORY.write_text(
            "# theory.md — structural model of the bottleneck (rewrite each round)\n"
            "# You are a SCIENTIST explaining WHY this model fails on this problem, not a\n"
            "# search over knobs. The bottleneck is a MISMATCH between the model's\n"
            "# inductive biases and the problem's structure. Name both, then test the mismatch.\n\n"
            "## Model inductive biases / assumptions (what the architecture, loss, aug bake in)\n"
            "# e.g. global attention vs 32x32 locality; linear head; stochastic-depth prior;\n"
            "# BN momentum; what capacity is actually USED (attn_entropy, branch_ratio, dead_channels).\n"
            "(unknown yet — read `lab dashboard`, register findings)\n\n"
            "## Problem inductive biases / structure (what CIFAR-100 actually demands)\n"
            "# e.g. 20 superclasses, fine-grained WITHIN-superclass visual confusion, 32x32 low-res,\n"
            "# 300 train img/class; is the error semantic (across-superclass) or fine-grained (within)?\n"
            "(unknown yet — `lab errors` superclass split, per-class, NCM vs head)\n\n"
            "## The mismatch (the current mechanism, with the finding ids it rests on)\n"
            "# a structural claim: 'the model assumes A, the task needs B, so the gap is C'.\n\n"
            "## Ruled out (structural claim -> the result that killed it)\n\n"
            "## Next experiment = a PREDICTION of the mismatch\n"
            "# 'IF the mismatch is X, THEN intervention Y should change metric Z in direction D;\n"
            "#  if it does not, X is wrong.' Not 'try knob and see val.'\n")
    if not FINDINGS.exists():
        FINDINGS.write_text("[]\n")


def ensure_lab_wrapper():
    """Install the `lab` wrapper on PATH (so the agent can call `lab ...`)."""
    script = f"#!/bin/sh\nexec {sys.executable} {SRC / 'harness.py'} \"$@\"\n"
    for d in (Path("/usr/local/bin"), W / "bin"):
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


def ensure_belief_script():
    """Copy src/belief.py to the lab root so the agent runs `python3 belief.py`
    from its cwd. Refreshed every session start (harness-owned file)."""
    src = SRC / "belief.py"
    if src.exists():
        (ROOT / "belief.py").write_text(src.read_text())


def ensure_analysis_scripts():
    """Seed the harness-owned diagnostic scripts (src/analysis/*.py) into the
    lab root's analysis/ dir, like belief.py: refreshed every session start,
    the agent reads/runs them but the canonical copies live in git. These are
    the MEASURE frameworks: errors.py (lab errors), curves.py (lab curve),
    frontier.py (lab frontier). Agent-added scripts in the same dir are
    overwritten only if they share a name with a canonical one."""
    src_dir = SRC / "analysis"
    if not src_dir.is_dir():
        return
    dst = ROOT / "analysis"
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src_dir.glob("*.py")):
        (dst / p.name).write_text(p.read_text())
