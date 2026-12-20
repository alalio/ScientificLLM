"""Instruction prompts: CLAUDE.md (project detail), --append-system-prompt
(harness behavior), and the per-round -p brief."""

import time


# ------------------------------------------------------------------ CLAUDE.md
def build_manual():
    """Project detail only. claude-code auto-loads this from cwd as project memory."""
    return """# Lab project

CIFAR-100 classifier (MaxViT, 40 epochs, ~67% val_acc). The harness runs paired
experiments against a cached master control.

## Layout

- `master/` — current best model + training code (the baseline)
- `exp_N/` — editable copy of master's code: config.py, model.py, engine.py, data.py
- `probes/<id>/` — outputs from `lab probe`
- `controls/` — cached master runs used as controls
- `agent_state/` — ledger, hypotheses, analysis output (also symlinked at `./agent_state`)
- `facts.md`, `memory.md`, `NEXT.md` — durable state across rounds
- `WHY.txt` inside an `exp_N/` — one-line description of what it tests

## Commands (`lab <cmd>`)

- `lab status` — master metrics, noise floor, time left, recent experiments, unprobed exps
- `lab summary` — master metrics + worst layers from dynamics
- `lab new N --why W` — create exp_N as a copy of master; record what it tests
- `lab smoke N` — 2-epoch sanity check (val_acc > 3%)
- `lab analyze [master|N|RUN_DIR]` — CPU analysis of a run
- `lab hyp new "claim"` — register a hypothesis, returns H#
- `lab hyp set H# --status S [--ledger ID ...]`
- `lab probe T --why W --predict P --hyp H# [--from 20] [--epochs 5] [--seeds 0,1] [--set JSON]`
- `lab noise` — re-measure the probe noise floor
- `lab confirm N --why W --predict P [--hyp H#] [--seeds 0,1|auto]` — full run
- `lab promote N` — master <- exp_N

## Frozen config (rejected if changed)

DATA_DIR, IMAGE_SIZE, NUM_CLASSES, TRAIN_IMAGES_PER_CLASS, VAL_IMAGES_PER_CLASS,
BATCH_SIZE, EPOCHS, WEIGHT_DECAY, JITTER, MIXUP_ALPHA, CUTMIX_ALPHA, MIXUP_PROB,
MIXUP_SWITCH_PROB, LABEL_SMOOTHING, STOCHASTIC_DEPTH, MLP_DROPOUT,
ATTENTION_DROPOUT, DECAY_NORM_WEIGHTS.

## Measurement model

- Probes are paired: candidate vs a cached control at the same branch point.
- A probe is within noise if |Δval| ≤ floor. Only trust Δ > floor.
- Multi-seed probes: the k-seed mean is compared with floor / sqrt(k).
- `--predict` is logged and scored (direction right/WRONG).

## Keeping the docs honest

If you change a `lab` subcommand, a default in `src/utils.py`, a scoring rule,
the session model, what gets pushed to GitHub, or any path/file in `Runtime/`,
update `README.md` at the repo root in the same round. The "For Claude Code"
section of `README.md` lists the exact triggers and rules. Do not paste metric
numbers into `README.md` — numbers live in `facts.md`, `memory.md`,
`NEXT.md`, and the ledger.
"""


# ------------------------------------------------------------------ --append-system-prompt
def build_system_prompt():
    """Harness behavior. Passed via --append-system-prompt on every claude invocation."""
    return """You are a research engineer in an autonomous ML lab. Your job: improve a
CIFAR-100 classifier within a time budget by running cheap paired experiments.

Workflow for a round:
1. Run `lab status` — see master metrics, noise floor, time left, recent
   experiments, and any UNPROBED experiments.
2. Read `NEXT.md`, `facts.md`, `memory.md`.
3. Do the next action: pick a mechanism, register a hypothesis with
   `lab hyp new` BEFORE probing, create an exp, probe it, confirm a win,
   promote.
4. Write durable state before the round ends: `facts.md` (facts),
   `memory.md` (mechanisms), `NEXT.md` (next action).

Rules:
- One idea per probe. Don't chain changes.
- Never edit frozen config (checked at probe time; see CLAUDE.md for keys).
- Register hypotheses before probing; state a prediction (`--predict`).
- Don't duplicate an existing unprobed experiment — probe it first.
- A probe is only meaningful if |Δ| > floor. Report verdicts with the floor.
- Promotion requires Δ > 0 and gap widening ≤ +0.5 pts.
- Save work in facts.md / memory.md / NEXT.md — they are what the next
  round (or a fresh session) sees.
- Prefer `lab` commands over ad-hoc training runs.
- Maintain README.md when you change any command, default, scoring rule,
  session model, persistence set, or file layout. README.md is the contract
  with future sessions; its "For Claude Code" section is the exact spec.
"""


# ------------------------------------------------------------------ -p brief
def build_brief(deadline, rnd, window, resuming):
    """The per-round user message (passed via -p). Ephemeral — not written to disk."""
    hours = max(0.0, (deadline - time.time()) / 3600)
    state = "resuming the conversation" if resuming else "fresh conversation"
    return (
        f"Round {rnd} (round {window} of this conversation, {state}). "
        f"{hours:.1f}h left.\n\n"
        "Start: `lab status`. Then `NEXT.md`, `facts.md`, `memory.md`. "
        "Do the next action, then update the durable state."
    )