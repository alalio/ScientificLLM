# ScientificLLM

> Autonomous ML research lab: an LLM agent (Claude Code on a local Qwen4) runs
> cheap, paired experiments on a CIFAR-100 classifier, keeps a durable ledger of
> what it learned, and resumes across sessions as if it never stopped.

**Version**: 3.1 · **Last updated**: 2026-12-26 · **Model**: Qwen4-35B-A3B (UD-IQ4_XL) · **Harness**: `src/harness.py`

---

## Table of contents

1. [Quick start](#quick-start)
2. [What this is, and what it is not](#what-this-is-and-what-it-is-not)
3. [Architecture](#architecture)
4. [Directory layout](#directory-layout)
5. [Setup](#setup)
6. [Running a session](#running-a-session)
7. [Command reference (`lab`)](#command-reference-lab)
8. [The measurement model](#the-measurement-model)
9. [The diagnostic cycle](#the-diagnostic-cycle)
10. [The session model](#the-session-model)
11. [Persistence across sessions](#persistence-across-sessions)
12. [Configuration reference](#configuration-reference)
13. [Files in `Runtime/`](#files-in-runtime)
14. [Extending the harness](#extending-the-harness)
15. [Troubleshooting](#troubleshooting)
16. [FAQ](#faq)
17. [For Claude Code: README maintenance contract](#for-claude-code-readme-maintenance-contract)

---

## Quick start

**In a fresh Kaggle "GPU T4 x2" session with Internet = On:**

```python
import os
os.environ["GITHUB_REMOTE"] = "https://github.com/<you>/ScientificLLM.git"
os.environ["GITHUB_TOKEN"]  = "<your-PAT>"
!bash /kaggle/working/ScientificLLM/run.sh
```

`run.sh` clones (or pulls) this repo, restores `Runtime/` state, installs
`claude-code` + `llama-server` if missing, downloads the Qwen4 GGUF, starts the
local API server, and `exec`s `src/harness.py`. The harness resumes the previous
conversation (if any), skips baseline/noise retraining (if their outputs are
already in `Runtime/`), and loops rounds until the deadline.

**What the agent does in each round**: read `lab status`, read `NEXT.md`,
`facts.md`, `memory.md`, then run one cycle of the
[diagnostic cycle](#the-diagnostic-cycle): MEASURE (diagnose with numbers),
HYPOTHESISE (≥ 2 competing explanations), REGISTER (`lab hyp new` +
`python3 belief.py new`, before any result), TEST (one paired probe), UPDATE
(only `belief.py` sets status; facts.md / memory.md / NEXT.md). On a **fresh
conversation** it first runs the memory-digest ritual: read the whole
`memory.md`, compress it into `MEMORY_DIGEST.md` (≤ 300 lines), then read the
digest + the other relevant data before work. It communicates with the world
only via `lab <subcommand>` — see [Command reference](#command-reference-lab).

---

## What this is, and what it is not

**What it is**

- A **research loop**: an LLM proposes a change to a training recipe, the
  harness runs a **paired probe** (candidate vs cached control at the same
  branch point), scores it against a **measured noise floor**, and either
  **promotes** the change or records it as refuted.
- **Persistent**: knowledge (`facts.md`, `memory.md`, `NEXT.md`, ledger,
  hypotheses), the baseline (weights + metrics), the noise floor, and the
  *conversation itself* survive across session restarts via a curated GitHub
  push.
- **Auditable**: every experiment is a diff + a metrics file; every decision is
  a ledger record; every round is a resumable Claude conversation.

**What it is not**

- **Not a training framework.** The actual training code lives in
  `lol-baseline/`; the harness never rewrites it except to copy `train.py` /
  `analyze.py` into experiment directories as owned files.
- **Not a hyperparameter sweep.** One idea per probe. Multi-seed is explicit.
  Early kill fires if the candidate loses by more than `KILL_MARGIN` for
  `KILL_PATIENCE` consecutive epochs from `KILL_FROM_EPOCH`.
- **Not a general coding agent.** The LLM's only job is to improve the metric
  on a fixed 40-epoch CIFAR-100 recipe under a fixed budget. It has no network
  access, no cloud GPUs, no way to escape the sandbox.

**The scientific contract**

The harness compares the candidate against the *master* (the current best) at a
fixed branch point, on the same seed, on the same data. A result is only
"real" if the paired delta exceeds the measured noise floor. Multi-seed probes
use `floor / sqrt(k)`. Promotion requires `Δval > 0` and gap widening
`≤ GAP_TOL`. Everything else is a refutation.

Every cycle is **MEASURE → HYPOTHESISE → REGISTER → TEST → UPDATE** (see
[The diagnostic cycle](#the-diagnostic-cycle)): no tuning experiment without a
registered hypothesis (`lab hyp new`) that explains a measurement, and claims
are pre-registered with priors in `belief.py` — only `belief.py` sets belief
status, and only `ESTABLISHED` beliefs may be called facts.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────────────────┐
│                              harness.py                                    │
│  setup · session_loop · main() · CLI dispatcher                            │
│                                                                            │
│  ┌───────────────┐   ┌───────────────┐   ┌────────────────────────────┐    │
│  │ claude_code.py│   │  profiler.py  │   │  tools.py                  │    │
│  │  claude_cmd   │   │  Profiler     │   │  Job, run_jobs, cmds       │    │
│  │  run_claude   │   │  make_view    │   │  probe/confirm/noise/…     │    │
│  └───────┬───────┘   └───────┬───────┘   └────────────┬───────────────┘    │
│          │                   │                        │                    │
│          ▼                   ▼                        ▼                    │
│  ┌───────────────┐   ┌───────────────┐   ┌────────────────────────────┐    │
│  │  prompt.py    │   │  sync.py      │   │  utils.py                  │    │
│  │  manual       │   │  push/pull    │   │  paths, I/O, hashing,      │    │
│  │  sys_prompt   │   │  curated set  │   │  precheck, config parsing  │    │
│  │  brief        │   │               │   │  GPU, llama, helpers       │    │
│  └───────────────┘   └───────────────┘   └────────────────────────────┘    │
│                                                                            │
│  ┌───────────────┐                                                         │
│  │  promote.py   │   promotion_rule · cmd_promote                         │
│  │  pretty.py    │   live view (optional)                                 │
│  └───────────────┘                                                         │
└────────────────────────────────────────────────────────────────────────────┘
                                    │
        ┌───────────────────────────┼────────────────────────────┐
        ▼                           ▼                            ▼
   ┌──────────┐              ┌──────────┐                 ┌──────────┐
   │ llama-   │              │ claude-  │                 │ train.py │
   │ server   │◀── REST ────▶│ code     │                 │ (DDP)    │
   │ (Qwen4)  │              │ (agent)  │                 │          │
   └──────────┘              └──────────┘                 └──────────┘
    127.0.0.1:8001             runtime/                 2× T4 (0,1)
                               claude-qwen/                 one job
                                                            at a time
```

**The key separation of concerns:**

| Module | Responsibility | Does NOT do |
|---|---|---|
| `utils.py` | Paths, constants, file I/O, hashing, precheck, config parsing, process/GPU, llama control | Business logic, training, LLM calls |
| `prompt.py` | The three prompt strings: `build_manual()` (CLAUDE.md), `build_system_prompt()` (harness behavior), `build_brief()` (per-round) | Side effects, file writes |
| `profiler.py` | Parse the Claude stream (turns, context, tool count), live view | Spawn processes |
| `claude_code.py` | Build the CLI command, spawn the Claude process, enforce caps, run the session loop | Decide what the prompt is |
| `test_session_loop.py` | Stdlib-only tests for the session loop's no-experiment stop (`python3 src/test_session_loop.py`) | Anything at runtime |
| `belief.py` | The pre-registered belief registry (`new` / `test` / `show`); the ONLY thing that sets belief status | Training, session lifecycle, prompt design |
| `test_belief.py` | Stdlib-only tests for `belief.py` (`python3 src/test_belief.py`) | Anything at runtime |
| `tools.py` | `Job` / `run_jobs`, every `lab` subcommand, probe/confirm/noise, reconciliation | Session lifecycle |
| `sync.py` | Curated git push/pull across sessions | Decide what is durable |
| `harness.py` | Setup, `session_loop`, `main()`, CLI dispatcher | Command implementations |
| `promote.py` | Promotion rule, `cmd_promote` | Prompt design |
| `pretty.py` | Live stream rendering (optional) | Parsing semantics |

**The single training job at a time rule**: `run_jobs()` sets `GPU_BUSY`,
holds it for the duration of the batch, and runs jobs sequentially on all
training GPUs (DDP when >1). Nothing else runs on the GPUs while a job is in
flight.

**The single agent rule**: one Claude Code process at a time. The harness does
not run `run_claude` and `run_jobs` concurrently — a probe is launched *by* the
agent, blocked on, and the agent continues only when the probe finishes.

---

## Directory layout

```
ScientificLLM/                          ← the git repo
├── README.md                           ← this file
├── .gitignore                          ← Runtime/** excluded, sync force-adds curated
├── run.sh                              ← one-shot: clone + setup + exec harness
├── lol-baseline/                       ← master template (never edited by agent)
│   ├── analyze.py
│   ├── config.py                       ← hyperparameters; frozen block
│   ├── data.py
│   ├── engine.py
│   ├── model.py
│   └── train.py                        ← harness-owned (agent cannot edit)
│
├── src/                                ← harness code
│   ├── harness.py                      ← main entry
│   ├── utils.py
│   ├── prompt.py
│   ├── profiler.py
│   ├── claude_code.py
│   ├── test_session_loop.py            ← session-loop tests (stdlib only)
│   ├── belief.py                       ← pre-registered belief registry (copied to lab root at start)
│   ├── test_belief.py                  ← belief.py tests (stdlib only)
│   ├── tools.py
│   ├── sync.py
│   ├── promote.py
│   ├── pretty.py
│   └── setup_claude_qwen.sh            ← installs llama-server, claude, launcher
│
└── Runtime/                            ← gitignored; sync force-adds a curated subset
    ├── lab/                            ← ROOT for the agent
    │   ├── master/                     ← current best, copy of lol-baseline/
    │   │   ├── config.py model.py engine.py data.py
    │   │   ├── train.py analyze.py     ← restored from lol-baseline/
    │   │   ├── CLAUDE.md
    │   │   └── run/
    │   │       ├── metrics.json        ← 40-epoch curve + final_val_acc
    │   │       ├── dynamics.jsonl      ← per-epoch diagnostics
    │   │       ├── state.pt            ← final checkpoint
    │   │       ├── ckpt_ep20.pt        ← branch point 1
    │   │       ├── ckpt_ep30.pt        ← branch point 2
    │   │       └── CODE_HASH
    │   ├── exp_N/                      ← one per experiment
    │   │   ├── config.py model.py engine.py data.py
    │   │   ├── WHY.txt                 ← one-line description of what it tests
    │   │   ├── CLAUDE.md
    │   │   └── runs/
    │   │       ├── full_s0/            ← confirm output (seed 0)
    │   │       ├── full_s1/
    │   │       └── smoke_<ts>/
    │   ├── probes/<id>/                ← one per probe
    │   │   ├── code.diff               ← unified diff vs master
    │   │   ├── exp_N_s0/metrics.json
    │   │   └── exp_N_s1/metrics.json
    │   ├── controls/<hash>_f<from>_e<epochs>_s<seed>/  ← cached master runs
    │   ├── noise/f<from>_e<epochs>_s<seed>/            ← noise-measurement runs
    │   ├── facts.md                    ← accumulated facts (F1, F2, …)
    │   ├── memory.md                   ← mechanisms + ruled out
    │   ├── MEMORY_DIGEST.md            ← memory.md compressed (≤300 lines), written at session start
    │   ├── NEXT.md                     ← next action for the next round
    │   ├── CODE_MAP.md                 ← generated symbol map
    │   ├── CLAUDE.md                   ← the manual (written at harness start)
    │   ├── belief.py                   ← copy of src/belief.py (refreshed at start)
    │   ├── analysis/                   ← diagnostic scripts — the MEASURE step.
    │   │                                 Harness-provided (src/analysis/, seeded at
    │   │                                 start): errors.py, curves.py, frontier.py
    │   │                                 + anything the agent adds
    │   └── agent_state -> ../../agent_state   ← symlink for the agent's cwd
    │
    ├── agent_state/
    │   ├── ledger.jsonl                ← every probe/confirm/promote/new/reset/belief_*
    │   ├── hypotheses.json             ← H1, H2, … with status + ledger ids
    │   ├── beliefs.json                ← pre-registered beliefs (belief.py registry)
    │   ├── noise.json                  ← measured noise floor + metadata
    │   ├── deadline.json               ← the session deadline
    │   ├── harness.json                ← harness version + GPU count
    │   ├── session.json                ← last known claude session_id (for --resume)
    │   ├── claude.jsonl                ← raw audit log of the JSON stream
    │   ├── train_times.jsonl           ← per-job durations
    │   ├── settings.json               ← claude-code settings (permissions, env)
    │   └── analysis/master_run.json    ← cached `lab analyze master` output
    │
    └── claude-qwen/                    ← installed by setup_claude_qwen.sh
        ├── bin/
        │   ├── claude                  ← claude-code binary
        │   ├── llama-server            ← llama.cpp server
        │   └── claude-qwen             ← launcher (env vars + exec claude)
        ├── claude-config/              ← the CONVERSATION (what --resume reads)
        │   └── projects/-kaggle-working-lab/<sid>.jsonl
        ├── llama.cpp/                  ← build tree
        └── llama-server.log
```

**Outside the repo** (never pushed):

```
/kaggle/tmp/claude-qwen/models/qwen4/   ← GGUF (~20 GB)
/kaggle/working/cifar-100-python/       ← CIFAR-100 (~300 MB)
```

---

## Setup

### Requirements

- Kaggle notebook with **Accelerator = GPU T4 x2** and **Internet = On**
- A GitHub repo (this one) and a personal access token with `repo` scope
- Optionally: a Kaggle dataset (mounted at `/kaggle/input/`) with
  `claude-qwen/bin/claude` and `claude-qwen/bin/llama-server` to skip the ~25-min
  build. If not present, `setup_claude_qwen.sh` installs/builds them.

### Environment variables (required for cross-session persistence)

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `GITHUB_REMOTE` | ✅ for sync | — | `https://github.com/<user>/ScientificLLM.git` |
| `GITHUB_TOKEN` | ✅ for sync | — | PAT with `repo` scope |
| `GITHUB_BRANCH` | — | `main` | branch used for push/pull |
| `HARNESS_GPUS` | — | `0,1` | training GPU ids |
| `HARNESS_HOURS` | — | `12` | session wall-clock budget |
| `HARNESS_N_ROUNDS_BEFORE_RESET` | — | `1` | see [session model](#the-session-model) |

### First session (fresh clone)

```bash
cd /kaggle/working
GITHUB_REMOTE=https://github.com/<you>/ScientificLLM.git \
GITHUB_TOKEN=ghp_... \
bash ScientificLLM/run.sh
```

`run.sh` will:

1. Clone `ScientificLLM/` if not present; otherwise `git fetch` + `git reset --hard`.
2. Invoke `src/setup_claude_qwen.sh`:
   - Clone/fetch again (idempotent).
   - Install `llama-server` (restore from `/kaggle/input` or build from source) — once.
   - Install `claude` binary — once.
   - Download Qwen4 GGUF to `/kaggle/tmp/` — every fresh Kaggle session (not in git).
   - Stop any old `llama-server`, wait for GPU memory to be free.
   - Start `llama-server` on `127.0.0.1:8001` with `--ctx-size 262144`.
   - Write the `claude-qwen` launcher; symlink into `/usr/local/bin`.
   - Smoke-test a tool call through `/v1/messages`.
3. `exec python3 src/harness.py` — setup, baseline (24 min first time),
   noise measurement (12 min first time), session loop.

### Subsequent sessions

Same command. On the second run:

- `git reset --hard` restores `Runtime/` (baseline checkpoints, ledger,
  conversation).
- `ensure_baseline()` sees `metrics.json` with `epochs_done == 40` and
  `ckpt_ep20.pt` present → **skips 24 min**.
- `ensure_noise()` sees `noise.json` → **skips 12 min**.
- `_load_sid()` returns the previous `session_id` → first round uses
  `--resume <sid>` → the conversation continues mid-turn.

### Updating the harness

```bash
# Edit src/*.py, commit, push.
# Next session: setup pulls the new code. `reset_if_harness_changed()` will
# wipe baseline/controls/noise (numbers are not comparable across harness
# versions). That is intentional.
```

**Do not edit `src/*.py` while a session is running** — the running process
imported the old code. The harness hash will change, and next startup will
reset. This is the correct behaviour; it just means "one harness version per
run."

---

## Running a session

### As a notebook cell

```python
import os
os.environ["GITHUB_REMOTE"] = "https://github.com/<you>/ScientificLLM.git"
os.environ["GITHUB_TOKEN"]  = "<your-PAT>"
!bash /kaggle/working/ScientificLLM/run.sh
```

### What you will see

```
frozen this session: DATA_DIR='/kaggle/working', IMAGE_SIZE=32, NUM_CLASSES=100, ...
training GPUs: 0,1 (one job at a time, DDP when more than one)
session mode: capped rounds (60 tools/150 turns/60 min), conversation reset
              every 1 round(s) — unless productive

===== round 1 (resuming conversation, round 1/1 of it, stale=0) =====
[turn 1] step=  7.2s run=   7.2s ctx= 15406 tools=0 (total 0)
[turn 2] step=  0.0s run=   7.2s ctx= 15406 tools=1 (total 1)
▶ Bash  lab status 2>&1 | tail -40
  ◀ ok · 16 lines · 1362 chars
     master: final_val_acc 65.5 | best 66.73 @ep39 | train-val gap 10.78
     ...
[turn 3] ...
```

### Stopping

- **`touch Runtime/lab/STOP`** — the loop exits after the current round.
- **No new experiment** — after `NO_EXP_STOP_ROUNDS` consecutive rounds with no
  probe/confirm/promote ledger record and no training activity (doc-only rounds
  don't count), the loop drains any active training and exits. Logged as a
  `no_exp_stop` ledger record.
- **Ctrl-C / Kaggle "Interrupt"** — SIGTERM → `finally` → `stop()` + `_push_safe("session_end")`.
- **Deadline** — `HARNESS_HOURS` from start; loop exits 10 min before.

All three paths push to GitHub before exiting.

---

## Command reference (`lab`)

`lab` is a thin wrapper installed by the harness on `PATH`. Every subcommand
is implemented in `src/tools.py` and dispatched through `tools.COMMANDS`.

### `lab status`

**What it does**: print master metrics, noise floor, time left, recent
experiments, open hypotheses, open beliefs, and any **unprobed experiments**.
The agent runs this first in every round.

**What it prints** (abridged):

```
master: final_val_acc 65.5 | best 66.73 @ep39 | train-val gap 10.78 pts
        (last 3 ep) | code a1384d28f8ae
state: /kaggle/working/ScientificLLM/Runtime/agent_state | ledger: .../ledger.jsonl
       | hypotheses: .../hypotheses.json | beliefs: .../beliefs.json
noise: probe floor ±1.22 pts (branch 20, 5 epochs, paired rms 0.611 over 6)
       full-run seed Δ 0.14; promotion threshold 0.6; gap may widen at most +0.5
time left: 10.84 h
beliefs: 2 open, 1 ESTABLISHED, 1 REFUTED (python3 belief.py show)
  B3: the ep40 plateau is a noise floor, not a capacity limit [d_val_acc_last3 > 0.6]
UNPROBED experiments (differ from master, never probed): [exp_2]
  exp_2: random erasing H5
recent experiments:
  belief B1 REGISTERED (before result): ... [d_val_acc_last3 > 0.6] priors {...}
  probe 1219-185815 master {...} from 0+10: Δ 0.38 Δgap -0.11 [within noise] ...
  new exp_1 code a1384d28f8ae | PARTITION_SIZES [8,4,4,4]
NEXT.md says: ...
```

**What the agent uses it for**: orientation at the start of every round. The
`UNPROBED` line (FIX 3) prevents the agent from re-creating an experiment that
already exists but was never probed. The `beliefs:` block shows what is
registered and what is already `ESTABLISHED` (a fact) before the agent
registers anything new.

**Absolute paths** (FIX 2): the `state:` line tells the agent the exact paths
(ledger, hypotheses, beliefs), so `agent_state/ledger.jsonl` (via the symlink)
*and* the full path both work.

---

### `lab summary`

**What it does**: master metrics + the **worst** layers from `dynamics.jsonl`
(highest `ece`, most `dead_channels`, lowest `upd_ratio`, lowest
`branch_ratio`, highest `attn_entropy`, highest `logit_std`). The "worst"
view is what tells the agent *where* the model is broken. Plus one line per
measurement framework whose JSON exists in `agent_state/analysis/`:
`errors` (top-k, NCM vs head, CKA, val-ceiling estimate), `frontier`
(peak cell + Pareto front + hints), `curves` (asymptote + budget-for-target
per axis).

**When to use it**: after the model has finished training, to diagnose. Not
needed every round.

---

### `lab new N --why W`

**What it does**: create `Runtime/lab/exp_N/` as a copy of `master/`'s editable
files. Writes a ledger record with the `why`, and `Runtime/lab/exp_N/WHY.txt`.
Warns if other unprobed experiments exist.

**Flags**: `--why` (recommended; stored in `WHY.txt` and ledger; shown by
`lab status`).

**What the agent should do next**: edit `exp_N/config.py`, `exp_N/model.py`,
`exp_N/engine.py`, or `exp_N/data.py` to implement the idea. Then `lab smoke N`
then `lab probe N`.

**What it refuses**: creating an exp_N whose code is identical to master (the
probe would be a no-op).

---

### `lab smoke N`

**What it does**: a 2-epoch sanity run of `exp_N` from scratch. Pass if
`val_acc > 3%` (well above chance for 100 classes = 1%).

**Why it exists**: cheap correctness gate. If `exp_N` has a syntax error,
shape mismatch, or a bug that kills early training, `smoke` catches it in ~1
minute instead of the agent launching a 6-minute probe and discovering it in
the probe's crash output.

**What the agent should do**: always `smoke N` before `probe N`.

---

### `lab analyze [master|N|RUN_DIR] [--ckpt F] [--images 5000]`

**What it does**: run `analyze.py` (CPU-only) on a run directory. Dumps a
JSON file to `Runtime/agent_state/analysis/<name>.json`. The `--images` flag
controls the calibration-sampling count.

**What it writes**: `Runtime/agent_state/analysis/master_run.json` (for
master) — a large JSON with per-layer weight norms, activation branch ratios,
gradient norms, calibration metrics. This is the raw material for diagnosing
"why is the model bad", not a human-readable summary.

**When to use it**: after a full master run, or after a surprising probe
result, to understand the failure mode.

---

### Measurement frameworks: `lab errors` → `lab curve` → `lab frontier`

Three harness-owned MEASURE frameworks that decompose "why not 90%" into
**representation/data × budget × knobs** with no overlap. Each maps to ≥ 2
competing hypotheses the cycle can register and separate. **Run them in order
3 → 1 → 2** (cheapest + most decisive first): `errors` decides whether the
question is about the head, the features, or the data; `curve` then says
whether the winning axis is even affordable; `frontier` is the most expensive
and only pays off once budget and representation are ruled out. They are
measurements, not tuning: each JSON carries *hints* (decision rules), the
agent registers a belief per hint, and only `belief.py` sets the status. A
framework winner is promoted only through the normal probe → confirm →
promote path. The canonical scripts live in `src/analysis/` and are seeded
into `Runtime/lab/analysis/` at every session start (`ensure_analysis_scripts`,
like `belief.py`).

#### `lab errors [--run DIR] [--images 5000] [--tail-frac 0.05]`

**Framework 3 — error structure + data ceiling** ("is 90% even measurable
here?"). CPU-only against the existing checkpoints (`ckpt_ep20/30`,
`state.pt`), ~5-10 min. Measures: **top-k accuracy** (k = 1, 3, 5, 10 — the
most decisive number for the 90% question), **superclass confusion**
(name-keyed CIFAR-100 superclass mapping; coverage is reported — errors
within a superclass = fine-grained confusion, across = semantic confusion),
**mapping-free per-class error concentration** (top-10 class share,
normalised entropy), **NCM/prototype analysis** on penultimate features
(nearest-class-mean accuracy vs the trained head + mean per-class Fisher
ratio), **linear CKA** ep20 ↔ final (is the representation still changing
late?), and a **val-set noise audit** (rank val images by mean loss across
checkpoints; the consistently-wrong top-loss tail estimates the val split's
own ceiling). Separates *H-head* (top-10 high and NCM ≫ head → the decision
boundary binds, optimization-fixable) vs *H-representation* (top-10 ≈ top-1,
NCM ≈ head → features can't separate the classes) vs *H-data-ceiling*
(errors concentrate on an identifiable ambiguous tail → the measurable
ceiling is below the target). Output: `agent_state/analysis/errors.json`;
`lab summary` gains a top-k + concentration line.

#### `lab curve [--seeds 0] [--fracs 0.25,0.5] [--short 10,20] [--target 90]`

**Framework 1 — learning-curve scaling** ("is 90% a budget problem?"). GPU:
short from-scratch runs (10, 20 epochs) + train-set subsample runs at 25% /
50% (7.5k / 15k images) via the diagnostic-only env `HARNESS_DATA_FRAC`
(honored by `train.py`; `TRAIN_IMAGES_PER_CLASS` stays frozen; a run with
frac ≠ 1 is never probe-able or promotable — a measurement, not a recipe
change). The master's own 40-epoch curve is reused for free. Fits
`val_acc(B) = a − b·B^(−c)` per axis and reports the **asymptote** (irreducible
error at infinite budget), the **budget needed for the target** if the curve
allows it, `val_at_4x_budget`, and whether the curve is **still rising steeply
at ep40** (slope over the last 3 epochs). Separates *H-budget* ("curve still
rising; the target needs B* — recipe fine, budget binding") vs *H-ceiling*
("curve saturates well before ep40 — no budget reaches the target;
recipe/capacity binding"). Runs are cached under
`Runtime/lab/curve/<master_hash>/`; output: `agent_state/analysis/curves.json`
→ one belief per axis, e.g. `curve_at_4x_budget > 0.75`. Cost ~35 min GPU.

#### `lab frontier [--from 20] [--epochs 5] [--seeds 0] [--aug 0,0.5,1,2] [--wd 0.01,0.1,0.5] [--extra JSON]`

**Framework 2 — regularization factorial** ("is the gap variance or bias?").
GPU: a 2-D grid (augmentation strength — scales `MIXUP_ALPHA`,
`CUTMIX_ALPHA`, `JITTER` — × `WEIGHT_DECAY`), ~12 cells, each a **5-epoch
paired probe from ep20** against the cached master control (the master cell
*is* the control; cells are cached under `Runtime/lab/frontier/<hash>/`).
Every cell records `(train_clean_acc, val_acc)` (last-3-epoch means); the
output is the **Pareto front** in the (bias, variance) plane plus its peak.
Separates *H-variance* (peak beats the master cell by > floor → the gap is
memorisation, knobs mis-set) vs *H-bias* (train_clean caps across the grid →
optimisation binding) vs *H-knobs-exhausted* (peak at the master cell, knobs
only trade one coordinate for the other → structural). `--extra` applies
further overrides (e.g. `LABEL_SMOOTHING`, `STOCHASTIC_DEPTH`, `MLP_DROPOUT`,
`ATTENTION_DROPOUT`) to every cell. Note: these knobs are policy-frozen for
`lab probe --set`; the frontier sweeps them via `HARNESS_SET` as a
harness-owned measurement — promoting a winning cell needs the normal path,
i.e. the operator unfreezing the knob first. Cost ~30-45 min. Output:
`agent_state/analysis/frontier.json`; `lab summary` gains a frontier-peak line.

---

### `lab hyp new "claim"`

**What it does**: append a hypothesis to `Runtime/agent_state/hypotheses.json`
with status `open`, created timestamp, and empty `ledger` list. Prints the id
(`H1`, `H2`, …).

**When to use it**: **before** any probe. The harness records the hypothesis
id in every probe ledger record; the agent is expected to state one so future
sessions can see the causal chain.

---

### `lab hyp set H# --status S [--ledger ID ...]`

**What it does**: update `H#`. `--status` ∈ `{open, confirmed, refuted,
inconclusive}`. `--ledger` can be given multiple times; ids are deduplicated
into the hypothesis's ledger list.

**The status semantics**:

| Status | When |
|---|---|
| `open` | registered, no decisive evidence yet |
| `confirmed` | promoted, or a probe with `Δ > floor` and `Δgap ≤ GAP_TOL` |
| `refuted` | probe with `Δ < -floor`, or confirm shows `Δ < 0` |
| `inconclusive` | probe with `|Δ| ≤ floor` (inside noise) |

---

### `belief.py` — the pre-registered belief registry (a script, not a `lab` subcommand)

The harness copies `src/belief.py` to the lab root at session start, so the
agent runs it from its cwd: `python3 belief.py ...`. Storage:
`Runtime/agent_state/beliefs.json` (synced). Every `new` / `test` also appends
a `belief_new` / `belief_test` record to the ledger.

**REGISTER (before looking at any result):**

```bash
python3 belief.py new B1 "the ep40 plateau is a noise floor, not a capacity limit" \
    prior 0.9 0.2 d_val_acc_last3 ">" 0.6 \
    --note "p(pass|true)=0.9: ...; p(pass|false)=0.2: ...; threshold: ..."
```

- `ID` — any unique token (`B1`, `B2`, …).
- `prior P_PASS_IF_TRUE P_PASS_IF_FALSE` — the probability the criterion passes
  if the claim is true / if it is false. Both must be in (0, 1]; the command
  warns if they cannot discriminate.
- `metric OP threshold` — the criterion, `OP` ∈ `>` `>=` `<` `<=`.
- `--note` — the one-line justification of each probability (required by the
  cycle; stored and shown by `show`).

**TEST (one result per seed):** your script writes the metric to a JSON file
(top level, or one nesting level deep), then:

```bash
python3 belief.py test B1 0 result.json
```

`belief.py` extracts the metric, evaluates the criterion, updates the posterior
by sequential Bayes from the registered priors, and **sets the status** — no
other code or agent writes it:

| Status | When |
|---|---|
| `open` | registered, no result yet |
| `inconclusive` | results in, posterior between 0.05 and 0.95 |
| `ESTABLISHED` | posterior ≥ 0.95 — a **fact**; cite the code version + settings belief.py prints |
| `REFUTED` | posterior ≤ 0.05 — drop the explanation |

**SHOW:** `python3 belief.py show [B#]` — all beliefs with posteriors,
criteria, and justifications. `lab status` prints open beliefs every round.

Tests: `python3 src/test_belief.py` (stdlib only).

---

### `lab probe T --why W --predict P --hyp H# [--belief B#] [--from F] [--epochs E] [--seeds S] [--set JSON]`

**What it does**: run a **paired probe** — candidate `T` (master or `N`)
against a **cached control** (master at the same branch point, same seed), for
`E` epochs starting from branch point `F`. Multi-seed is supported.

**Pre-registration gates** (precheck refuses the probe otherwise):

- `--hyp H#` must already exist in `hypotheses.json` — no tuning experiment
  without a registered hypothesis that explains a measurement.
- `--belief B#` (optional) must already exist in `beliefs.json` (registered
  with `python3 belief.py new` BEFORE the probe). Recorded in the ledger.

**Flags**:

| Flag | Default | Meaning |
|---|---|---|
| `T` | — | `master` (probe a `--set` on master) or `N` (probe `exp_N`) |
| `--why` | required | one-line rationale, stored in ledger |
| `--predict` | required | your predicted `Δval` (e.g. `"+0.8"`). Scored for direction right/wrong. |
| `--hyp` | required | hypothesis id (e.g. `H6`) |
| `--from` | `20` | branch epoch; must be `0`, `20`, or `30` |
| `--epochs` | `5` | 1..10 |
| `--seeds` | `0` | comma-separated; paired control per seed |
| `--set` | `{}` | JSON overrides for config (applied to a copy of master if `T=master`, else applied to `exp_N` — but `exp_N` already differs, so `--set` is usually empty for `exp_N`) |

**What it checks before running (PRECHECK)**:

- `--from` ∈ `{0, 20, 30}` (branch point exists).
- `--from + --epochs ≤ EPOCHS` (fits inside a full run).
- `--set` does not touch frozen config (rejected).
- Target's editable files parse (syntax check).
- Target is not identical to master (with no `--set`).

**What it runs**: for each seed, a control (cached if possible) then the
candidate. Sequential on all training GPUs. Early kill fires if
`curve_val_acc` is below master's curve for `KILL_PATIENCE` consecutive epochs
starting from `KILL_FROM_EPOCH`.

**What it prints** (per seed):

```
== exp_6 seed 0 vs control ==
  epoch  Δval_acc  Δval_loss  Δclean_train_loss  Δgap(pts)
      1     +0.12    -0.0012             +0.0034      -0.34
      2     -0.45    -0.0034             +0.0089      -0.12
      ...
```

**What it prints** (summary):

```
== summary over 2 seed(s): Δval_acc +0.30 (per seed: +0.62, -0.02), Δgap -0.48
   (limit +0.5) -> within noise (floor ±0.86); you predicted +0.8 (direction right)
```

**What it writes**: a `probe_started` ledger record at start, a `probe` record
at end, plus `Runtime/lab/probes/<id>/code.diff` and per-seed `metrics.json`.

**The noise rule**: `|Δmean| ≤ floor/sqrt(k)` → "within noise". The floor
comes from `noise.json`. A k-seed mean is compared with `floor/sqrt(k)`
because the noise scales as `1/sqrt(k)` for independent seeds.

---

### `lab noise [--from F] [--epochs E] [--seeds 6]`

**What it does**: re-measure the **noise floor**. Runs `n_seeds` null probes:
master vs master (identical code), same branch point, same epochs, different
seeds. Computes RMS of the paired deltas and the floor
`max(2 * rms * SIGMA_UB80[n], 0.15)`.

**Why it exists**: the floor is what makes a probe interpretable. Without it,
"+0.38" is a number with no units. With it, "within noise" is a claim.

**When to use it**: only at session start (automatic) or if the harness version
changes (`reset_if_harness_changed`). Not after every probe.

---

### `lab confirm N --why W --predict P [--hyp H#] [--seeds auto|0,1|0]`

**What it does**: a **full 40-epoch run** of `exp_N`. Not a probe — this is the
real test. Compares `final_val_acc` against master's `final_val_acc` and
`tail_gap` against master's `tail_gap`.

**`--seeds auto`** (default): seed 0 first. If the result is in the **grey
zone** `0 < Δ < full_run_threshold()`, run seed 1 too. If seed 0 is a clear
win (`Δ ≥ threshold`), clear loss (`Δ ≤ 0`), or a gap violation (`Δgap > GAP_TOL`),
stop after seed 0 — a second seed would be a waste.

**`--seeds 0,1`**: explicitly run both.

**What it prints**: per-seed final metrics, plus a promotion hint at the end.

**When to use it**: only after a probe shows a signal `> floor`. A full run
is 12 min; don't burn it on a noise-level result.

---

### `lab promote N`

**What it does**: `master ← exp_N` (atomic: copy editable files, copy the run
directory, write a `promote` ledger record with the gain and Δgap).

**Refuses to promote if**: `delta < 0`, or `delta` is not > `full_run_threshold()`,
or `d_gap > GAP_TOL`. Use `--force` to override (logged with a reason).

**What happens next**: `master/run/metrics.json` and checkpoints are the new
baseline; the next probe's control is the new master. `reset_if_harness_changed`
does *not* fire (the harness hash is unchanged).

---

### `lab reset` (rare)

Manually trigger the same reset that `reset_if_harness_changed` does:
archive the baseline, controls, and noise floor to `/tmp/stale_runs_<ts>/`,
record a `reset` ledger entry. Use when you want to force re-measurement
without editing the harness.

---

## The measurement model

The harness's job is to make a **noisy 40-epoch training run** into a
**reliable yes/no signal** about one change. That requires four pieces:

### 1. Paired controls

Every probe is `candidate` vs `control` at the **same branch point**, **same
seed**, **same data**, **same LR schedule**. The control is master's run
cached at `Runtime/lab/controls/<master_hash>_f<from>_e<epochs>_s<seed>/`.

Because both runs share a branch point and a seed, the delta
`candidate - control` is much less noisy than either absolute number. This is
why a 5-epoch probe from epoch 20 can detect a 1-point effect that a 40-epoch
absolute comparison would drown in seed noise.

### 2. The noise floor

Measured once by running `N` null probes: master vs master (identical code),
same branch point, different seeds. The RMS of those `N` paired deltas is
`rms`. The floor is

```
floor = max(2 * rms * SIGMA_UB80[n], 0.15)
```

`SIGMA_UB80[n]` is an 80% upper confidence bound on the true σ given `n`
samples (from chi-square). This inflates `rms` to account for the small sample
size. With `n=6`, `SIGMA_UB80[6] = 1.5` — the floor is deliberately
conservative.

A probe is **within noise** if `|Δmean| ≤ floor / sqrt(k)` where `k` is the
number of seeds. A 2-seed mean is compared with `floor/√2` because two
independent seeds halve the variance.

A probe is **beyond noise** if `|Δmean| > floor / sqrt(k)` — a real effect
(direction right if `Δ > 0`, wrong if `Δ < 0`).

### 3. The gap tolerance

Train-val gap widening (`Δgap = candidate_gap - control_gap`, averaged over
the last 3 epochs) must be `≤ GAP_TOL = 0.5`. A change that improves val_acc
by memorizing more is not a promotion — it's a fit gain.

The verifier appends `"gap widened X: a fit gain, not generalisation"` to the
verdict string when this happens.

### 4. Multi-seed

`--seeds 0,1` runs two paired comparisons. The summary reports per-seed Δ
and the mean. Verdict uses `floor / sqrt(k)`.

For `confirm`, the seeds run in **auto** mode by default: seed 0 decides clear
wins and losses; seed 1 is run only if the result is in the grey zone
`0 < Δ < full_run_threshold()`. This is a cost-saving heuristic — a decisive
seed-0 result doesn't need seed-1 confirmation.

### The full decision tree

```
Probe result (k seeds):
├── |Δmean| ≤ floor/√k        → within noise  → hypothesis: inconclusive
├── Δmean < -floor/√k         → worse          → hypothesis: refuted
├── Δmean > floor/√k          → better         → candidate for confirm
│   └── Δgap > GAP_TOL        → fit gain       → do not confirm
│   └── Δgap ≤ GAP_TOL        → real gain      → run confirm
│
Confirm result (seed 0 first, then seed 1 if grey zone):
├── Δ < 0                     → do not promote → hypothesis: refuted
├── 0 < Δ < full_run_threshold → grey zone     → confirm seed 1, decide on mean
├── Δ ≥ threshold             → promote        → hypothesis: confirmed
└── Δgap > GAP_TOL            → do not promote → fit gain
```

---

## The diagnostic cycle

The agent does **not** go from hypothesis to experiment. Every cycle is
**MEASURE → HYPOTHESISE → REGISTER → TEST → UPDATE**, enforced by the system
prompt (`prompt.build_system_prompt()`) and gated by tooling:

```
MEASURE      split the problem, report a number for each part:
               optimisation  — is training loss still falling at the end?
                               gradient noise, top Hessian eigenvalue
                               (analysis/grad_noise.py, analysis/hessian_spectrum.py)
               bias          — accuracy on clean training data
                               (curve_train_clean_acc, lab summary)
               variance      — train-minus-val gap, per class too
                               (lab summary, analysis/perclass_calibration.py)
               noise         — spread across seeds (noise.json) and across
                               halves of the validation set
               frameworks    — the "why not 90%" decomposition, in order
                               3 → 1 → 2 (see Measurement frameworks):
                               lab errors  (head / features / data ceiling)
                               lab curve   (budget vs recipe ceiling)
                               lab frontier (variance vs bias vs structural)
HYPOTHESISE  ≥ 2 competing explanations for the measurement; for each, a
             measurement on which they predict different results. Theory
             (bias-variance, flatness, PAC-Bayes) suggests hypotheses; it is
             never evidence.
REGISTER     BEFORE looking at the result:
               lab hyp new "claim"                                  → H#
               python3 belief.py new B# "claim" prior p_t p_f \
                   metric ">" threshold --note "justification"      → B#
             lab probe refuses an unregistered --hyp (precheck).
TEST         lab probe ... --hyp H# --belief B#  (or a script that writes the
             metric to a JSON file), then one result per seed:
               python3 belief.py test B# SEED result.json
UPDATE       only belief.py sets the status. Call something a fact only if it
             is ESTABLISHED, and state the code version and settings it was
             measured on (belief.py prints both; the agent copies them into
             facts.md).
```

If the explanations cannot be separated, the agent says so instead of
registering. If nothing is left to test within the rules, it writes `STOP`
(the file `Runtime/lab/STOP`) with the open questions in `facts.md` /
`NEXT.md`. See [belief.py](#beliefpy--the-pre-registered-belief-registry-a-script-not-a-lab-subcommand)
for the registry's exact semantics.

---

## The session model

A **session** is one `src/harness.py` process. It runs until the deadline, the
`STOP` file, `ROUND_MAX_STALE` consecutive stale rounds, or
`NO_EXP_STOP_ROUNDS` consecutive rounds with **no new experiment**.

**What "no new experiment" means**: a round produces no ledger record of kind
`probe_started` / `probe` / `confirm` / `promote` (see `exp_mark()` in
`src/claude_code.py`) and no training is active (`GPU_BUSY` alive). Doc-only
rounds do **not** count as experiments — even though doc edits reset `stale`
via `progress_mark()`, they increment the no-experiment counter. This guards
the endless-loop failure mode: a session whose agent keeps rewriting
`facts.md` / `NEXT.md` without launching anything would otherwise run to the
deadline. Before stopping, the loop waits for any active training to finish
(drain), so the `finally`-block `kill --all` never hits a running job. The stop
is logged as a `no_exp_stop` ledger record. Test: `src/test_session_loop.py`.

Inside a session, the harness runs **rounds**. Each round is one `claude-code`
process invocation that produces one round of agent work (some number of
turns). The conversation is **resumed** across rounds if `N_ROUNDS_BEFORE_RESET > 1`
(see below).

### `HARNESS_N_ROUNDS_BEFORE_RESET`

| Value | Behaviour |
|---|---|
| `-1` | One long session, never reset, no per-round caps. `SESSION_MAX_TURNS = 200` caps one process. |
| `1` (default) | Each round is nominally a new conversation, **but** FIX 4: a **productive** round keeps the conversation warm. Reset only on stale / empty resume / `ctx > 200k`. |
| `N > 1` | Up to `N` rounds per conversation; FIX 4 still keeps a productive conversation warm past `N`. |

**What "productive" means**: `progress_mark()` (sum of sizes + max mtime of
`ledger`, `NEXT.md`, `hypotheses.json`, `facts.md`, `CODE_MAP.md`) changed
during the round.

**Why FIX 4 matters**: resetting the conversation costs ~4–6 tool calls of
orientation (re-read `lab status`, re-read `facts.md`, re-find the ledger
path). At 20 tools/round, that's 25% of the budget thrown away. Qwen4 is 256k
context — there's no reason to reset a productive conversation.

**What resets it** (even when FIX 4 would keep it warm):

- `stale > 0` (the previous round made no progress)
- `last_res.turns == 0` (the resume was empty — the conversation is broken)
- `last_res.last_ctx > CTX_RESET_THRESHOLD` (default 200k, 76% of 256k)

### Per-round budget

| Cap | Default | Meaning |
|---|---|---|
| `ROUND_TURNS` | 150 | max assistant turns in one claude process |
| `ROUND_TOOLS` | 60 | max tool calls in one claude process |
| `ROUND_WALL_S` | 3600 | max wall time of one claude process |
| `ROUND_MAX_STALE` | 3 | stop after this many no-progress rounds in a row |
| `NO_EXP_STOP_ROUNDS` | 3 | stop after this many consecutive rounds with no new experiment (doc-only rounds don't count) |
| `SESSION_MAX_TURNS` | 200 | per-process cap in single-session mode |

When a cap hits, the process is killed; the harness prints `[round stopped:
tool_cap 20]` and starts the next round (or stops, if `ROUND_MAX_STALE` is
reached).

### What a round looks like

```
1. ensure_llama_ready()   — if a job is still running from a killed round, wait;
                            clear stale GPU_BUSY; restart llama-server if dead.
2. reconcile_probes()     — record any probe whose ledger write was interrupted
                            by a kill (the candidate metrics exist on disk).
3. FIX 4: maybe reset the conversation (see above).
4. build_brief()          — "Round N (resuming), X h left. Start: lab status."
                            (fresh conversation: prefixed with the memory-digest
                            ritual — read memory.md → MEMORY_DIGEST.md → orient)
5. run_claude()           — one process, --resume <sid> if warm.
6. progress_mark() diff   — productive? push to GitHub if so. Reset stale counter;
                            update the no-experiment counter (an experiment ledger
                            record or active training resets it).
7. loop                   — until deadline / STOP / stale / no new experiment
                            (drain active training first).
```

### What the agent sees

The agent's **entire** input per round is:

1. **System prompt** (claude-code built-in) + `--append-system-prompt` (harness
   behavior, from `prompt.build_system_prompt()`).
2. **CLAUDE.md** (project detail, auto-loaded by claude-code from cwd).
3. **Conversation history** if `--resume` (all previous rounds).
4. **The brief** (`-p "Round N …"`).

Everything else is fetched by the agent via `lab` commands and file reads.

The system prompt enforces the [diagnostic cycle](#the-diagnostic-cycle)
(MEASURE → HYPOTHESISE → REGISTER → TEST → UPDATE); CLAUDE.md documents
`belief.py` and the `analysis/` diagnostic scripts. The cycle is gated by
tooling, not just words: `lab probe` refuses an unregistered `--hyp`, and
only `belief.py` writes belief status.

On a **fresh conversation** the brief also opens with the memory-digest
ritual: read the whole `memory.md`, compress it into `MEMORY_DIGEST.md`
(≤ `MEMORY_DIGEST_LINES`, default 300), then read the digest + `facts.md` +
`NEXT.md` + `lab status` before starting work — the digest is the agent's
knowledge of past experiments, used to shape the next hypothesis.

---

## Persistence across sessions

The harness pushes a **curated subset** of `Runtime/` to GitHub after every
productive round and at session end. On the next session, `setup_claude_qwen.sh`
pulls, and the harness sees the restored state and skips expensive work.

### What survives

| Category | Files | Size | Why it matters |
|---|---|---|---|
| Knowledge | `facts.md`, `memory.md`, `MEMORY_DIGEST.md`, `NEXT.md`, `CODE_MAP.md`, `CLAUDE.md` | ~10 KB | "What did I learn / what's next" |
| Ledger | `Runtime/agent_state/ledger.jsonl`, `hypotheses.json`, `beliefs.json` | ~50 KB × rounds | "What was tried, what was decided, what was pre-registered" |
| Diagnostics | `Runtime/lab/analysis/*.py`, `Runtime/agent_state/analysis/*.json` | ~50 KB | The MEASURE step: scripts + their output, reusable across sessions |
| Noise | `Runtime/agent_state/noise.json` | ~5 KB | "What counts as real" |
| Baseline | `Runtime/lab/master/run/{metrics.json, dynamics.jsonl, state.pt, ckpt_ep20.pt, ckpt_ep30.pt}` | ~135 MB **one-time** | Skip 24-min baseline retrain; enables `--from 20/30` |
| Master code | `Runtime/lab/master/{config,model,engine,data,train,analyze}.py` | ~50 KB | The current best recipe |
| Exps | `Runtime/lab/exp_*/{config,model,engine,data}.py`, `WHY.txt` | ~50 KB each | Re-runnable |
| Probes | `Runtime/lab/probes/*/code.diff`, per-seed `metrics.json` | ~50 KB each | Re-analyzable |
| Controls | `Runtime/lab/controls/*/metrics.json` | ~50 KB each | Cache hits |
| Conversation | `Runtime/claude-qwen/claude-config/projects/**` | ~10–50 MB | `--resume <sid>` |
| Session id | `Runtime/agent_state/session.json` | <1 KB | The resume target |

### What does NOT survive (by design)

| Category | Why | Recovery |
|---|---|---|
| Model GGUF (`/kaggle/tmp/`) | ~20 GB, outside repo | `setup_claude_qwen.sh` re-downloads (~5 min) |
| llama-server, claude binaries | ~150 MB, restore-able from `/kaggle/input` | Setup: `/kaggle/input` hit (instant) or rebuild (~25 min) |
| llama.cpp build tree | ~500 MB, rebuildable | `REBUILD=1` |
| CIFAR-100 | ~300 MB, re-downloadable | Setup |
| Non-master `*.pt` | 45 MB × 50+ runs | Not needed for resume |
| `agent_state/claude.jsonl` | Duplicate of `claude-config` | Not needed |
| `llama-server.log` | Debug only | — |

### How sync works

`src/sync.py` has:

- `INCLUDE_FILES` — explicit list (curated)
- `INCLUDE_GLOBS` — globs for per-exp / per-probe / conversation paths
- `EXCLUDE_GLOBS` — belt-and-suspenders drops (`*.pt` outside master, `bin/`,
  `llama.cpp/`, `agent_state/claude.jsonl`)

`push_state(reason)` stages with `git add -f` (bypasses `.gitignore`'s
`Runtime/**`), commits if there is a diff, pushes. Small delta per round;
~140 MB only on first push and on promotions (new master checkpoints).

`pull_state()` does `git fetch && git checkout -B && git reset --hard` — a
destructive reset of tracked files. Untracked files (the GGUF, CIFAR) are
preserved.

### When sync runs

| Event | Call |
|---|---|
| Harness startup, before `ensure_master` | `sync.ensure_repo()`, `sync.pull_state()` |
| After every productive round | `sync.push_state("round_N")` |
| On deadline / STOP / SIGTERM | `sync.push_state("session_end")` |
| `reset_if_harness_changed` | not sync — archives to `/tmp`, records a `reset` ledger entry |

### The conversation resume

`claude_code.py` builds:

```python
claude-qwen --resume <sid> -p "<brief>" --settings <settings.json>
            --append-system-prompt "<harness behavior>"
            --allowedTools Read,Write,Edit,Glob,Grep,Bash
            --max-turns <N> --verbose --output-format stream-json
```

`<sid>` comes from `Runtime/agent_state/session.json`, which is written after
every round (`_save_sid`). claude-code finds the conversation in
`CLAUDE_CONFIG_DIR/projects/-kaggle-working-lab/<sid>.jsonl`, which
`sync` pushes under `Runtime/claude-qwen/claude-config/projects/**`.

**If the conversation is lost** (session.json deleted, jsonl missing, corrupt
resume): the harness starts a fresh conversation. All knowledge still
survives — `lab status` and `NEXT.md` re-orient the new conversation. The
conversation is a *bonus*, not a *requirement*, for resume.

---

## Configuration reference

### `Runtime/lab/master/config.py` — frozen constants

These are rejected by `probe --set` and refused by `precheck` if changed:

`DATA_DIR`, `IMAGE_SIZE`, `NUM_CLASSES`, `TRAIN_IMAGES_PER_CLASS`,
`VAL_IMAGES_PER_CLASS`, `BATCH_SIZE`, `EPOCHS`, `WEIGHT_DECAY`, `JITTER`,
`MIXUP_ALPHA`, `CUTMIX_ALPHA`, `MIXUP_PROB`, `MIXUP_SWITCH_PROB`,
`LABEL_SMOOTHING`, `STOCHASTIC_DEPTH`, `MLP_DROPOUT`, `ATTENTION_DROPOUT`,
`DECAY_NORM_WEIGHTS`.

Everything else in `config.py` is editable per experiment.

**Diagnostic-only env** (not a config key, not probe-able): `HARNESS_DATA_FRAC`
— honored by `train.py`'s `load_data`, subsamples the train split to the first
*f* fraction of images per class (deterministic; val/test untouched). Set only
by `lab curve` data-subsample runs; `probe`/`confirm` never set it, and a run
with frac ≠ 1 is never probe-able or promotable. It is a measurement of the
data axis, not a recipe change — `TRAIN_IMAGES_PER_CLASS` stays frozen.

### `src/utils.py` — harness constants

| Constant | Default | Meaning |
|---|---|---|
| `EPOCHS` | 40 | full-run length (matches `config.py`) |
| `BRANCH_EPOCHS` | `(20, 30)` | valid `--from` values |
| `MAX_PROBE_EPOCHS` | 10 | max `--epochs` for a probe |
| `NOISE_SEEDS` | 6 | null-probe count for noise floor |
| `TRAIN_GPUS` | `"0,1"` (env `HARNESS_GPUS`) | GPUs for training |
| `GAP_TOL` | 0.5 | max gap widening for a promotion |
| `KILL_FROM_EPOCH` | 20 | early-kill can only fire from here |
| `KILL_PATIENCE` | 3 | consecutive losing epochs |
| `KILL_MARGIN` | 1.0 | losing by this much triggers kill |
| `JOB_LIMIT_S` | 7200 | per-job wall cap (2 h) |
| `HOURS` | 12 (env `HARNESS_HOURS`) | session wall budget |
| `ROUND_TURNS` | 150 | max assistant turns per round |
| `ROUND_TOOLS` | 60 | max tool calls per round |
| `ROUND_WALL_S` | 3600 | max wall seconds per round |
| `ROUND_MAX_STALE` | 3 | stop after N no-progress rounds |
| `NO_EXP_STOP_ROUNDS` | 3 | stop after N consecutive rounds with no new experiment |
| `SESSION_MAX_TURNS` | 200 | per-process cap in single-session mode |
| `CTX_RESET_THRESHOLD` | 200_000 | reset conversation above this context |
| `MEMORY_DIGEST_LINES` | 300 (env `MEMORY_DIGEST_LINES`) | hard cap on the session-start memory digest (`MEMORY_DIGEST.md`) |

### `src/setup_claude_qwen.sh` — model / server env vars

| Variable | Default | Meaning |
|---|---|---|
| `PRESET` | `qwen4` | `qwen4` (256k), `qwen3.6` (64k), `qwen3.8` (32k) |
| `THINKING` | `on` | `on` (`--reasoning-effort low`) or `off` |
| `CTX` | per-preset | context size (overrides preset) |
| `PORT` | 8001 | llama-server port (127.0.0.1 only) |
| `WORK` | `/kaggle/tmp/claude-qwen` | model scratch (outside repo) |
| `REPO` | `/kaggle/working/ScientificLLM` | repo root |
| `KEEP` | `$REPO/Runtime/claude-qwen` | binaries, config, conversation |
| `REBUILD` | 0 | `1` → git update + incremental rebuild of llama.cpp |
| `FRESH` | 0 | `1` → full rebuild from scratch |
| `LLAMA_REF` | `77d428c` | pinned llama.cpp commit |
| `SKIP_HARNESS` | 0 | `1` → setup only, don't `exec harness.py` |

### `src/claude_code.py` — CLI flags passed to claude-code

- `--resume <sid>` — warm conversation (when `session.json` exists)
- `-p <brief>` — per-round user message
- `--settings <state/settings.json>` — permissions + env
- `--append-system-prompt <prompt.build_system_prompt()>` — harness behavior
- `--allowedTools Read,Write,Edit,Glob,Grep,Bash`
- `--max-turns <N>` — per-process cap
- `--verbose --output-format stream-json` — parseable output

### `src/utils.py` — paths (the single source of truth)

| Constant | Value |
|---|---|
| `W` | `/kaggle/working` |
| `REPO` | `/kaggle/working/ScientificLLM` |
| `SRC` | `$REPO/src` |
| `MASTER_SRC` | `$REPO/lol-baseline` |
| `RUNTIME` | `$REPO/Runtime` |
| `ROOT` | `$RUNTIME/lab` |
| `MASTER` | `$ROOT/master` |
| `STATE` | `$RUNTIME/agent_state` |
| `KEEP` | `$RUNTIME/claude-qwen` |
| `KEEP_BIN` | `$KEEP/bin` |
| `LAUNCHER` | `$KEEP_BIN/claude-qwen` |
| `WORK` | `/kaggle/tmp/claude-qwen` |
| `SELF` | `$SRC/harness.py` |
| `LEDGER` | `$STATE/ledger.jsonl` |
| `HYP` | `$STATE/hypotheses.json` |
| `NOISE_FILE` | `$STATE/noise.json` |
| `FACTS` | `$ROOT/facts.md` |
| `NEXT` | `$ROOT/NEXT.md` |
| `CODE_MAP` | `$ROOT/CODE_MAP.md` |

**Use these constants; do not hard-code paths.** The agent's cwd is `ROOT`
and `$ROOT/agent_state` is symlinked to `$STATE` (FIX 2), so both
`agent_state/ledger.jsonl` and `$STATE/ledger.jsonl` work — but the
authoritative paths are the constants.

---

## Files in `Runtime/`

Every file in `Runtime/` has a purpose and a lifecycle. This is the map so you
never need to grep the code to answer "what's this?".

### `Runtime/lab/`

| File | Written by | Read by | Survives session? |
|---|---|---|---|
| `facts.md` | agent | agent (start of round), `lab status` | ✅ pushed |
| `memory.md` | agent | agent | ✅ pushed |
| `MEMORY_DIGEST.md` | agent (session-start ritual: compress `memory.md` here) | agent (fresh conversations) | ✅ pushed |
| `NEXT.md` | agent | agent, `lab status` | ✅ pushed |
| `CODE_MAP.md` | `ensure_master` | agent | ✅ pushed |
| `CLAUDE.md` | `main()` (from `prompt.build_manual()`) | claude-code (auto-loaded) | ✅ pushed |
| `belief.py` | `ensure_belief_script()` (copy of `src/belief.py`) | agent (`python3 belief.py`) | ❌ (regenerated from src each start) |
| `analysis/*.py` | harness (`src/analysis/`, seeded at start) + agent | agent (MEASURE step), `lab errors/curve/frontier`, `lab summary` | ✅ pushed |
| `agent_state` | symlink → `Runtime/agent_state` | — | ✅ pushed (as symlink) |
| `master/` | `ensure_master` (first time), `promote` | probes/controls/agent | ✅ pushed (curated) |
| `exp_N/` | `lab new N` + agent edits | probes, confirms, agent | ✅ pushed (code + WHY + metrics only) |
| `probes/<id>/` | `lab probe` | analysis | ✅ pushed (diff + metrics only) |
| `controls/<hash>_f…_s…/` | `lab probe` / `lab noise` | probes | ✅ pushed (metrics only) |
| `noise/f…_s…/` | `lab noise` | `noise.json` | ✅ pushed (metrics only) |
| `STOP` | user (touch) | `session_loop` | ❌ |

### `Runtime/agent_state/`

| File | Written by | Purpose | Survives? |
|---|---|---|---|
| `ledger.jsonl` | every `lab` command (+ `belief.py`) | Append-only event log | ✅ |
| `hypotheses.json` | `lab hyp new` / `lab hyp set` | Hypothesis registry | ✅ |
| `beliefs.json` | `belief.py new` / `belief.py test` | Pre-registered belief registry (priors, criteria, posteriors, status) | ✅ |
| `noise.json` | `lab noise` | The noise floor | ✅ |
| `deadline.json` | `main()` | Session deadline | ✅ |
| `harness.json` | `reset_if_harness_changed` | Harness version stamp | ✅ |
| `session.json` | `_save_sid` | Last claude session id | ✅ |
| `settings.json` | `write_settings` | claude-code settings | ✅ (regenerated each start) |
| `train_times.jsonl` | `run_jobs` | Job durations | ✅ |
| `analysis/master_run.json` | `lab analyze master` | Cached analysis | ✅ |
| `analysis/<other>.json` | `lab analyze` | Per-run analysis | ✅ |
| `claude.jsonl` | `run_claude` | Raw JSON stream audit log | ❌ (regenerated; too big) |

### `Runtime/claude-qwen/`

| Path | Written by | Purpose | Survives? |
|---|---|---|---|
| `bin/claude` | `setup_claude_qwen.sh` | claude-code binary | ❌ (restore from `/kaggle/input` or rebuild) |
| `bin/llama-server` | `setup_claude_qwen.sh` | llama.cpp server | ❌ |
| `bin/claude-qwen` | `setup_claude_qwen.sh` | launcher | ❌ |
| `claude-config/projects/-kaggle-working-lab/<sid>.jsonl` | claude-code | **the conversation** | ✅ pushed |
| `claude-config/*` (other) | claude-code | settings, cache | ✅ pushed (whole `projects/` dir) |
| `llama.cpp/` | `setup_claude_qwen.sh` (build) | build tree | ❌ |
| `llama-server.log` | llama-server | debug | ❌ |

---

## Extending the harness

### Add a new `lab` subcommand

1. In `src/tools.py`, write `def cmd_foo(argv): ...`.
2. Add `"foo": cmd_foo` to `COMMANDS` at the bottom of `src/tools.py`.
3. Update this README's [Command reference](#command-reference-lab).
4. Add a ledger record pattern if the command produces state the agent
   should see in `lab status`.
5. Bump the "Last updated" line at the top of this README.

The CLI dispatcher in `src/harness.py` (`if __name__ == "__main__": ...`) picks
up the new command automatically.

### Add a new probe dimension

If you want probes to vary something that isn't a config override (e.g. a
different branch point), it's a chain:

1. `utils.py` — add the constant (e.g. `BRANCH_EPOCHS = (10, 20, 30)`).
2. `tools.py` — add `--from 10` to the `cmd_probe` argparse; extend
   `control_job` to cache at the new branch point (the `f{frm}` segment
   already parameterises it — should be free).
3. `harness.py` — if the branch point is a new stage, ensure `ckpt_ep10.pt`
   exists; if not, `ensure_master` / `ensure_baseline` need to save it.
4. `sync.py` — add `ckpt_ep10.pt` to `INCLUDE_FILES` so it survives.
5. This README — update the probe section.

### Add a new durable file

If the agent should read/write a new file across sessions:

1. Create it in `utils.py` (as a `Path` constant).
2. Read/write it in `tools.py` (via `read_json` / `write_text`).
3. Add its path to `sync.INCLUDE_FILES` (curated push).
4. If it should be visible in `lab status` or `progress_mark`, update
   `cmd_status` / `progress_mark` in `tools.py` and `utils.py`.
5. Update [Files in Runtime/](#files-in-runtime) in this README.

### Add a new command in setup_claude_qwen.sh

1. Edit the script.
2. If it changes what lives where, update `utils.py` paths and
   [Configuration reference](#configuration-reference).
3. If it changes what gets pushed, update `sync.py`.
4. Update [Setup](#setup) and [Persistence](#persistence-across-sessions).

### Change the model or context

1. In `setup_claude_qwen.sh`, add a preset (or change the default).
2. In `utils.py`, update `CTX_RESET_THRESHOLD` to ~76% of the new context.
3. In `prompt.build_system_prompt()`, if the model has different
   reasoning/format conventions, adjust wording.
4. Update the header line of this README.
5. Run a session and check `[turn 1] ... ctx=...` doesn't trip the
   reset threshold before the conversation is warm.

### Change what gets pushed

1. Edit `src/sync.py`'s `INCLUDE_FILES` / `INCLUDE_GLOBS` / `EXCLUDE_GLOBS`.
2. Edit `.gitignore` if the change affects broad patterns.
3. Update [Persistence across sessions](#persistence-across-sessions) in this
   README (the "What survives" / "What does NOT survive" tables).
4. **Test**: a fresh session must still `ensure_baseline()` → skip, and
   `_load_sid()` → resume. If either fails, the sync change broke resume.

---

## Troubleshooting

### Harness starts but baseline re-runs (24 min wasted)

`ensure_baseline()` retrains because one of these is true:

- `Runtime/lab/master/run/metrics.json` is missing or has `epochs_done != 40`
- `Runtime/lab/master/run/ckpt_ep20.pt` is missing
- `reset_if_harness_changed` fired (harness hash changed between sessions)

**Fix**: check `git log -1 --stat` to confirm `Runtime/lab/master/run/*` was
pushed; check `Runtime/agent_state/harness.json` matches the current hash. If
the harness changed, the reset is correct — the numbers aren't comparable.
To avoid it: don't edit `src/*.py` while a run is in progress.

### `--resume` starts a fresh conversation every round

- `Runtime/agent_state/session.json` missing or corrupt → `_load_sid()` returns
  `None` → new conversation. Check `Runtime/agent_state/session.json` exists
  and has an `sid`.
- `claude-config/projects/-kaggle-working-lab/<sid>.jsonl` missing → claude-code
  can't find the conversation. Check `Runtime/claude-qwen/claude-config/` was
  pulled from git.
- `res.turns == 0` on a resume → the harness prints `resume produced no turns;
  next round starts a fresh conversation` and resets `sid`. Check
  `Runtime/agent_state/claude.jsonl` for the actual error.

### `unrecognized_model` warning

claude-code's model registry doesn't know `qwen-local`. This is cosmetic — the
API calls work. It means claude-code falls back to generic handling (token
counting, context assumptions) rather than Claude-specific tailoring. This is
usually *desirable* for a non-Claude model.

### `llama-server` won't start

- GPU memory still held by a previous process: `nvidia-smi` to check;
  `pkill -x llama-server` and retry.
- Out of memory at 256k context: retry with `CTX=65536 bash
  setup_claude_qwen.sh` (or `CTX=131072` as a middle ground).
- Health check never returns `{"status":"ok"}`: tail
  `Runtime/claude-qwen/llama-server.log` for the actual error.

### `lab` command not found

`ensure_lab_wrapper()` installs the wrapper at `/usr/local/bin/lab` first,
falling back to `$KEEP_BIN/lab` and `$W/bin/lab`. If none of these are on
`PATH`, add the printed path:

```python
import os
os.environ["PATH"] = "/kaggle/working/ScientificLLM/Runtime/claude-qwen/bin:" + os.environ["PATH"]
```

### A probe's ledger write was lost (kill mid-probe)

`reconcile_probes()` (called at the top of every round) walks
`Runtime/lab/probes/*/` for ids that have a `probe_started` but no `probe`
record and writes a synthetic `probe` record with `status: ok_recovered` from
the on-disk `metrics.json` files. The verdict is computed the same way.

### `git push` rejected

Usually a concurrent push (two sessions) or a stale remote. `sync.push_state`
catches and prints — it does not retry. Fix:

```bash
cd ScientificLLM
git pull --rebase origin main
git push origin main
```

If the token is expired, `git remote set-url origin
https://<new-token>@github.com/<user>/ScientificLLM.git` (sync does this
automatically if `GITHUB_TOKEN` is set).

### `reset_if_harness_changed` wiped baseline after a small edit

Expected. Any change to `HARNESS_FILES` (`harness.py`, `utils.py`,
`prompt.py`, `profiler.py`, `claude_code.py`, `qwen_engine.py`, `bootstrap.py`,
`tools.py`, `sync.py`, `promote.py`, `belief.py`, `setup_claude_qwen.sh`)
changes the hash. To avoid: batch harness edits between runs; do not edit
during a run.

---

## FAQ

**Q: Why not just push everything to git?**
A: 20 GB of model + 500 MB of build tree + 50 × 45 MB non-master `.pt`
+ 300 MB CIFAR, per round. GitHub's 100 MB/file limit and 1 GB repo limit
would block it. The curated set is ~140 MB one-time, ~100–500 KB per round.

**Q: Why does the conversation matter if `facts.md` / `memory.md` / `NEXT.md` survive?**
A: The conversation carries *reasoning* (what was tried and abandoned, subtle
observations, "I noticed X is weird"), not just conclusions. The durable files
are a summary; the conversation is the working memory. Both are useful; the
conversation is a bonus, not a requirement.

**Q: Why is the noise floor so important?**
A: Without it, "+0.38" is a number. With it, "+0.38 ± 1.22" is
interpretable — inside noise, so the change didn't do anything. Every probe's
verdict is conditioned on the floor; every promotion is gated by it.

**Q: Why does `confirm --seeds auto` sometimes only run seed 0?**
A: If seed 0 is a clear win (`Δ ≥ threshold`), a clear loss (`Δ ≤ 0`), or a
gap violation (`Δgap > GAP_TOL`), seed 1 wouldn't change the decision.
Running seed 1 costs ~12 min; skipping it when it's pointless saves budget.

**Q: Why is `--append-system-prompt` used instead of putting behavior in `CLAUDE.md`?**
A: `CLAUDE.md` is *project detail* (layout, commands, frozen config);
`--append-system-prompt` is *harness behavior* (role, workflow, rules). The
convention in claude-code is that `CLAUDE.md` is auto-loaded as project
memory (the agent's cwd) and `--append-system-prompt` is the harness's
contribution to the model's instructions. Mixing them makes the manual stale
every time a behavior rule changes.

**Q: What if the model or context window changes?**
A: The harness doesn't hard-code model details — only `CTX_RESET_THRESHOLD`
(200k, 76% of 256k). If you switch to a 128k model, lower
`CTX_RESET_THRESHOLD` to ~100k in `utils.py`. The conversation will reset
sooner, but it will never overflow the window.

**Q: Can the agent edit the harness?**
A: No. `write_settings` denies `Read`/`Edit`/`Write` on `HARNESS_FILES` and
`src/`. The agent can edit `lol-baseline/`? No — `write_settings` denies
`Edit({SRC}/**)` which is `src/`. Editable targets are `exp_N/*` files,
which are copies of `master/*` (from `lol-baseline/`).

**Q: Can the agent run arbitrary code on the GPUs?**
A: It can `Bash` `python3` and call `train.py` directly if it wanted, but the
harness's workflow strongly prefers `lab probe` / `lab confirm`. In practice
the agent uses `lab` because that's what the system prompt tells it to. If
you want a hard gate, add a `deny` rule for direct `python3 -m
torch.distributed.run` in `write_settings`.

**Q: What's the difference between `master/` and `lol-baseline/`?**
A: `lol-baseline/` is the *template* — the untouched recipe that
`ensure_master` copies from on first run. `master/` is the *current best* —
what the agent's probes compare against, and what `lab promote` updates.
After a `lab promote N`, `master/` differs from `lol-baseline/`. Only
`lol-baseline/` is under version control as the canonical recipe; `master/`
is in `Runtime/` and synced via `sync.py`.

**Q: How do I reproduce a specific probe result?**
A: `Runtime/lab/probes/<id>/code.diff` has the diff vs master at that
probe's branch point; `metrics.json` under each seed has the full curve;
`Runtime/agent_state/ledger.jsonl` has the `probe_started` record with the
`--set` overrides. To rerun: check out `master/` at the commit corresponding
to the probe's `code_hash`, apply the diff (or recreate `exp_N` with the same
overrides), and call `lab probe` with the same `--from` / `--epochs` / `--seeds`.

**Q: How do I know the harness version that produced a given ledger record?**
A: `Runtime/agent_state/harness.json` stamps the hash at session start. Ledger
records don't carry the hash individually; cross-reference with the `reset`
record if the hash changed.

---

## For Claude Code: README maintenance contract

This README is the **contract** between the code, the current session, and
every future session. If the code and this README disagree, the README
misleads the next agent — so **fix drift immediately, even if it is not the
task you were given**.

### You MUST update this README in the same round when you:

- **add, rename, or remove** any `lab` subcommand (update [Command reference](#command-reference-lab) and the `COMMANDS` description)
- **change a default** in `src/utils.py` (budget, thresholds, paths, kill
  rules, session model) — update [Configuration reference](#configuration-reference)
- **change a scoring rule** (probe verdict, gap tolerance, promotion,
  multi-seed auto, noise floor formula) — update [The measurement model](#the-measurement-model)
- **change the session/round model** (`N_ROUNDS_BEFORE_RESET`,
  `CTX_RESET_THRESHOLD`, FIX 4 behavior) — update [The session model](#the-session-model)
- **change what is pushed/pulled** (`sync.py` `INCLUDE_FILES`,
  `INCLUDE_GLOBS`, `EXCLUDE_GLOBS`) — update [Persistence across sessions](#persistence-across-sessions)
- **add, rename, or remove** a file in `Runtime/` that participates in
  persistence — update [Files in `Runtime/`](#files-in-runtime)
- **add, rename, or remove** a module in `src/` — update [Architecture](#architecture)
  and the module-responsibility table
- **change the model or context window** — update the header line and
  `CTX_RESET_THRESHOLD` in [Configuration reference](#configuration-reference)
- **change the system prompt or `CLAUDE.md` content contract** — update
  [What the agent sees](#what-the-agent-sees) and the relevant prompt section

### Rules

1. **Keep the "Last updated" line current** at the top of this file.
2. **Do not paste metric numbers into this README.** Numbers live in
   `facts.md`, `memory.md`, `NEXT.md`, and `ledger.jsonl`. The README
   describes *how to get* numbers, not what they currently are. This is what
   keeps it from going stale every round.
3. **Keep tables in sync with code.** The `Command reference` table must match
   `tools.COMMANDS`. The `Configuration reference` tables must match the
   constants in `utils.py` and env vars in `setup_claude_qwen.sh`. The
   `Persistence` tables must match `sync.py`.
4. **Update the code map section if you change `utils.gen_code_map` or its
   callers.** `CODE_MAP.md` is generated; the README describes it, not its
   contents.
5. **If you spot drift** (README says X, code does Y), fix the README to match
   the code and add a one-line note to `facts.md` about the correction.
6. **Do not delete sections.** If a section is obsolete, replace its content
   with a short "Deprecated — see <link>" note and keep the heading, so old
   anchor links in `NEXT.md` / `memory.md` don't break.
7. **One README edit per round is fine.** Do not spend more than ~5 tool calls
   on it. If the change is large (e.g. new persistence layout), do it in a
   round dedicated to the doc update — but do it in that round, not later.

### How to check for drift (cheap)

```bash
# Commands table vs COMMANDS dict
python3 -c "import sys; sys.path.insert(0,'src'); import tools; print(sorted(tools.COMMANDS))"

# Utils constants vs README defaults
grep -E "^(ROUND_|SESSION_|CTX_RESET|KILL_|GAP_|JOB_|HOURS|EPOCHS|BRANCH_|MAX_PROBE|NOISE_)" src/utils.py

# Sync include list vs README persistence tables
python3 -c "import sys; sys.path.insert(0,'src'); import sync; print(sync.INCLUDE_FILES); print(sync.INCLUDE_GLOBS)"

# Actual Runtime layout vs README directory tree
find Runtime -maxdepth 3 -not -path '*/llama.cpp/*' -not -path '*/__pycache__/*' | head -80
```

If any of these disagree with the README, update the README.

### What the README is NOT allowed to claim

- A number (val_acc, noise floor, Δ, epoch count of a specific run) — those
  belong in `facts.md` / `memory.md` / `NEXT.md`.
- A path that is not in `utils.py` — always derive from constants.
- A command that is not in `tools.COMMANDS` — if you invent one, it will fail
  for the next agent.
- A behavior of `setup_claude_qwen.sh` that is not in the current script —
  if you change the script, update the README in the same round.

---

*End of README.*