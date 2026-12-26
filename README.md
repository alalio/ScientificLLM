# ScientificLLM

> Diagnosis-first autonomous ML research lab: an LLM agent (Claude Code on a
> local Qwen4) measures *why* a CIFAR-100 classifier fails, registers competing
> explanations and priors before looking at results, then tests them with paired
> probes and multi-seed confirmations that survive seed noise.

**Version**: 4.0 (`diagnosis-first`) · **Last updated**: 2026-12-26 · **Model**: Qwen4-35B-A3B (UD-IQ4_XL) · **Harness**: `src/harness.py`

---

## Table of contents

1. [Quick start](#quick-start)
2. [What this is, and what it is not](#what-this-is-and-what-it-is-not)
3. [Why the redesign: from tuner to scientist](#why-the-redesign-from-tuner-to-scientist)
4. [Architecture](#architecture)
5. [Directory layout](#directory-layout)
6. [Setup](#setup)
7. [Running a session](#running-a-session)
8. [Command reference (`lab`)](#command-reference-lab)
9. [The measurement model](#the-measurement-model)
10. [The diagnostic cycle](#the-diagnostic-cycle)
11. [The session model](#the-session-model)
12. [Persistence across sessions](#persistence-across-sessions)
13. [Configuration reference](#configuration-reference)
14. [Files in `Runtime/`](#files-in-runtime)
15. [Extending the harness](#extending-the-harness)
16. [Troubleshooting](#troubleshooting)
17. [FAQ](#faq)
18. [For Claude Code: README maintenance contract](#for-claude-code-readme-maintenance-contract)

---

## Quick start

**In a fresh Kaggle "GPU T4 x2" session with Internet = On:**

```python
import os
os.environ["GITHUB_REMOTE"] = "https://github.com/<you>/ScientificLLM.git"
os.environ["GITHUB_TOKEN"]  = "<your-PAT>"
os.environ["GITHUB_BRANCH"] = "diagnosis-first"
!bash /kaggle/working/ScientificLLM/run.sh
```

`run.sh` clones (or pulls) this branch, restores `Runtime/` state, installs
`claude-code` + `llama-server` if missing, downloads the Qwen4 GGUF, starts the
local API server, and `exec`s `src/harness.py`. The preserved baseline
(`Runtime/lab/master/run/`) is reused — **no baseline retraining** — and the
agent starts with clean memory.

**What the agent does in each round**: `lab status` → `lab diagnose` (MEASURE,
emits a content-addressed Mechanism Card `D######`) → state ≥ 2 competing
explanations with discriminating predictions → register `lab hyp new ...
--diagnosis D#` and `python3 belief.py new ... --diagnosis D#` *before* looking
at any result → test with `lab probe` or `lab confirm` → update via `belief.py`
and durable notes. There is **no memory-digest ritual** and doc edits are not
progress.

---

## What this is, and what it is not

**What it is**

- A **diagnosis-first research loop**: `lab diagnose` runs the CPU diagnostic
  instrument and emits a compact Mechanism Card (ranked mechanisms, competing
  explanations, discriminating predictions, legal levers). Every hypothesis,
  belief, probe and confirm is anchored to a `D#`.
- **Persistent**: knowledge (`facts.md`, `memory.md`, `NEXT.md`), Mechanism
  Cards, the ledger, hypotheses, beliefs, calibrated noise floors, the trained
  master baseline, and the conversation itself survive via a curated GitHub push.
- **Auditable**: every decision is a ledger record; every experiment is a diff +
  metrics file; every belief has priors, a pre-registered criterion and a
  per-seed posterior.

**What it is not**

- **Not a training framework.** Training and analysis code live in
  `lol-baseline/`; `train.py` and `analyze.py` are harness-owned (restored into
  every experiment directory; the agent cannot edit them).
- **Not a hyperparameter sweep.** One theory-backed idea per experiment. Legal
  mechanism levers are harness-owned hooks (`--hook KEY=VALUE`) or a single
  config/model change; frozen config keys are rejected.
- **Not a single-seed oracle.** `lab confirm` always runs ≥ 2 distinct full
  seeds of one recipe; killed or crashed runs are compute safety events, never
  evidence for or against a mechanism.
- **Not a general coding agent.** The agent has no network access, no cloud
  GPUs, and no way to edit harness code (`src/*`, `train.py`, `analyze.py`,
  `master/`).

**The scientific contract**

Every cycle is **MEASURE → HYPOTHESISE → REGISTER → TEST → UPDATE**, enforced
both by prompts and by tooling prechecks:

- No `lab probe` / `lab confirm` without a registered H# anchored to an existing
  Mechanism Card D# (and a matching calibration for probes).
- No belief status written by hand: only `python3 belief.py` sets
  `ESTABLISHED` / `REFUTED`, and only with ≥ 2 distinct seeds.
- No promotion on a single seed, on a killed run, on a fit gain
  (`Δgap > +0.5`), or against a `REFUTED` belief.
- `lab done` sets a durable STOP; doc-only rounds are capped.

---

## Why the redesign: from tuner to scientist

The previous harness had all the vocabulary of a scientist but the incentives
of a tuner. A quantitative audit of its legacy state (35 ledger rows: 17
`confirm`, 16 `new`, 2 `promote`, **0 `probe` / 0 `belief`**; 13 `hypotheses.json`
entries all with `ledger: []`; 19 run dirs, 7 `KILLED`; ~90+ health-check rounds)
showed five independent root causes, all fixed here:

| Root cause | What went wrong | Fix in `diagnosis-first` |
|---|---|---|
| **RC-A: denied diagnostics** | `write_settings()` denied `Read` on `dynamics.jsonl` and `analysis/master_run.json`, and `Runtime/lab/analysis/*.py` did not exist. The agent had to guess hyperparameters blind. | `lol-baseline/analyze.py` extended (calibration, gradient SNR, Hessian sharpness, spectral trajectory, per-class errors); tools denies removed; `lab diagnose` emits a compact `D######` Mechanism Card. |
| **RC-B: tuner reward** | Progress counted only `confirm`/`new`/`promote` ledger events; Qwen penalized `reasoning > 40000`, i.e. rewarded acting over thinking; doc-only rounds reset `stale` forever. | `substantive_mark()` counts diagnoses, calibrations, probes, confirms, promotions, belief updates; `MAX_DOC_ONLY_ROUNDS = 1`; `NO_EXP_STOP_ROUNDS = 3`; thinking penalty removed. |
| **RC-C: gates on unused tool** | Statistical gates (noise floor, `full_run_threshold`) were enforced on `lab probe`, which the agent never ran; `confirm --seeds auto` stopped after seed 0, and `promote` accepted a single-seed "both seeds beat master" shortcut. | `lab probe` requires a D#/H# and matching calibration; `lab confirm` **requires ≥ 2 seeds**; `lab promote` requires ≥ 2 completed seeds, no killed runs, registered H#/D#, no REFUTED belief, and a variance-derived, multiplicity-adjusted threshold. |
| **RC-D: legal levers blocked** | `FROZEN` + `code_hash` covered `train.py`, so EMA/SWA/TTA/logit adjustment were impossible without editing forbidden files. | Harness-owned `HOOK_KEYS = (EMA_DECAY, SWA_START, TTA, LOGIT_ADJUST)` via `--hook KEY=VALUE`; `MASTER/HOOKS` adoption on promotion; control-cache key includes hooks and `train_hash()`. Operator-only `HARNESS_UNFREEZE=EPOCHS`. |
| **RC-E: weak inference & loop integrity** | 16 comparisons on one fixed 10k val split with a ±1.56 floor measured on 5-epoch probes but decisions made on 40-epoch single-seed runs; `Job.losing()` killed still-climbing runs and kills were then cited as "REFUTED"; STOP was deleted at session start; `train_times.jsonl` not synced and `reset_if_harness_changed()` commented out. | Horizon-matched calibrations + `lab calibrate` for full-run σ; multiplicity-adjusted `full_run_threshold()`; early kill OFF for confirm (`KILL_CONFIRM=0`) and climbing guard for probes; killed runs cannot confirm/refute/promote; durable STOP cleared only by `lab resume`; sync + selective reset keyed by `train_hash()` (never wipes `MASTER/run`). |

Concrete signals that were previously withheld for master (`final_val_acc 68.49`):
`dynamics.still_climbing: true` (`slope_last5 = +0.161` pts/ep,
`gap_slope_last10 = +0.155` pts/ep), `head.corr_row_norm_vs_class_acc = 0.692`,
`val.mean_conf = 0.509` vs `acc = 0.680` (`ece = 0.172`),
`class_gap.corr_gap_vs_val_acc = -0.584`, and `stable_rank_frac_min` down to
`0.068`. All of these now appear on the Mechanism Card.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────────────────┐
│                              harness.py                                    │
│  CLI dispatcher (lab <cmd>) or engine launch (HARNESS_ENGINE)              │
│                                                                            │
│  ┌───────────────┐   ┌───────────────┐   ┌────────────────────────────┐    │
│  │ claude_code.py│   │ qwen_engine.py│   │  tools.py                  │    │
│  │  rounds/STOP  │   │  episodes     │   │  Job, run_jobs, cmds       │    │
│  └───────┬───────┘   └───────┬───────┘   │  probe/confirm/noise/...   │    │
│          │                   │           └────────────┬───────────────┘    │
│          ▼                   ▼                        ▼                    │
│  ┌───────────────┐   ┌───────────────┐   ┌────────────────────────────┐    │
│  │  prompt.py    │   │  profiler.py  │   │  diagnose.py / promote.py  │    │
│  │  manual       │   │  stream parse │   │  Mechanism Card / gate     │    │
│  │  sys_prompt   │   │  live view    │   ├────────────────────────────┤    │
│  │  brief        │   │               │   │  utils.py / sync.py        │    │
│  └───────────────┘   └───────────────┘   │  paths, hooks, hashes,     │    │
│                                          │  thresholds, git sync      │    │
│  ┌───────────────┐                       └────────────────────────────┘    │
│  │  bootstrap.py │   setup, baseline preservation, selective reset        │
│  │  belief.py    │   pre-registered belief registry (copied to lab root)  │
│  └───────────────┘                                                         │
└────────────────────────────────────────────────────────────────────────────┘
                                     │
         ┌───────────────────────────┼────────────────────────────┐
         ▼                           ▼                            ▼
    ┌──────────┐              ┌──────────┐                 ┌──────────┐
    │ llama-   │              │ claude-  │                 │ train.py │
    │ server   │◀── REST ────▶│ code     │                 │ (DDP)    │
    │ (Qwen4)  │              │ (agent)  │                 │ analyze.py│
    └──────────┘              └──────────┘                 └──────────┘
     127.0.0.1:8001             Runtime/lab/                2× T4 (0,1)
                                                            one job at a time
```

**Module responsibilities**

| Module | Responsibility | Does NOT do |
|---|---|---|
| `utils.py` | Paths, constants, hooks/hashing (`code_hash`, `train_hash`, `harness_hash`), progress/done markers, statistical thresholds, process/GPU, llama control | Business logic, training, LLM calls |
| `diagnose.py` | Build content-addressed Mechanism Cards from `analyze.py` reports (`D######`) | GPU work, prompt design |
| `prompt.py` | `build_manual()` (CLAUDE.md), `build_system_prompt()`, `build_brief()`, Qwen prompts | Side effects, file writes |
| `profiler.py` | Parse Claude stream (turns, context, tool count), live view | Spawn processes |
| `claude_code.py` | Claude CLI command, caps, permissions, round loop, durable STOP | Decide prompt content |
| `qwen_engine.py` | Direct llama-server DECIDE/PREPARE/FINAL episodes | Training |
| `bootstrap.py` | `ensure_master`, `ensure_baseline`, `ensure_noise`, `reset_if_harness_changed`, lab wrapper, state symlink | Session loop |
| `belief.py` | Pre-registered belief registry (`new`/`test`/`show`); the ONLY writer of belief status | Training, prompts |
| `tools.py` | `Job`/`run_jobs`, every `lab` subcommand, paired probes, calibrations, reconciliation | Session lifecycle |
| `promote.py` | Diagnosis-first promotion gate + atomic master swap | Prompt design |
| `sync.py` | Curated git push/pull across sessions | Decide what is durable |
| `test_session_loop.py`, `test_belief.py` | Stdlib-only unit tests (`python3 src/test_*.py`) | Anything at runtime |

**Single job at a time**: `run_jobs()` sets `GPU_BUSY` + `gpu_busy.json`, holds
them for the batch, and runs jobs sequentially on `TRAIN_GPUS` (DDP when >1).
**Single agent at a time**: the harness does not run the LLM and `run_jobs`
concurrently; `gpus_free()` saves the llama KV cache and stops llama-server
while training (skipped in `qwen` engine, where training uses a smaller context).

---

## Directory layout

```
ScientificLLM/                          ← git repo
├── README.md
├── .gitignore                          ← Runtime/** excluded; sync force-adds curated set
├── run.sh                              ← one-shot: clone + setup + exec harness
├── lol-baseline/                       ← canonical recipe template (never edited by agent)
│   ├── config.py model.py engine.py data.py
│   ├── train.py                        ← harness-owned: hooks, EMA/SWA/TTA, logit adjust
│   └── analyze.py                      ← harness-owned: full CPU diagnostic report
├── src/                                ← harness code (see Architecture)
└── Runtime/                            ← gitignored; sync force-adds curated subset
    ├── lab/                            ← agent cwd (ROOT)
    │   ├── master/                     ← current best + HOOKS + run/
    │   ├── exp_N/                      ← editable copy of master + runs/
    │   ├── probes/<id>/                ← paired probe diffs + per-seed metrics
    │   ├── controls/<hash>_f.._e.._s.._<sig>/
    │   ├── noise/f.._e.._s.._<sig>/    ← null probes + full master references
    │   ├── facts.md memory.md NEXT.md CODE_MAP.md CLAUDE.md
    │   ├── belief.py                   ← copy of src/belief.py (refreshed each start)
    │   ├── STOP                        ← durable stop (cleared only by lab resume)
    │   └── agent_state -> ../../agent_state
    ├── agent_state/
    │   ├── ledger.jsonl hypotheses.json beliefs.json noise.json
    │   ├── diagnostics/D######.json    ← Mechanism Cards (the evidence anchor)
    │   ├── analysis/*.json             ← full CPU diagnostic reports
    │   ├── harness.json session_done train_times.jsonl deadline.json ...
    └── claude-qwen/                    ← binaries + claude conversation JSONLs
```

Outside the repo (never pushed): `/kaggle/tmp/claude-qwen/models/qwen4/` (GGUF),
`/kaggle/working/cifar-100-python/` (CIFAR-100).

---

## Setup

### Requirements

- Kaggle notebook with **Accelerator = GPU T4 x2** and **Internet = On**
- GitHub repo and personal access token with `repo` scope
- Optionally a Kaggle dataset at `/kaggle/input/` with `claude` /
  `llama-server` binaries to skip the ~25-min build.

### Environment variables

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `GITHUB_REMOTE` | ✅ for sync | — | `https://github.com/<user>/ScientificLLM.git` |
| `GITHUB_TOKEN` | ✅ for sync | — | PAT with `repo` scope |
| `GITHUB_BRANCH` | — | `diagnosis-first` | branch for push/pull |
| `HARNESS_GPUS` | — | `0,1` | training GPU ids (must be exactly 2) |
| `HARNESS_HOURS` | — | `12` | session wall-clock budget |
| `HARNESS_ENGINE` | — | `claude-code` | `claude-code` or `qwen` |
| `HARNESS_N_ROUNDS_BEFORE_RESET` | — | `1` | `-1` = one long session; `N ≥ 1` = capped rounds |
| `HARNESS_KILL_CONFIRM` | — | `0` | `1` enables early kill on confirm (OFF by default: killed runs are not evidence) |
| `HARNESS_KILL_PROBES` | — | `0` | `1` enables early kill on cheap probes, with a climbing guard |
| `HARNESS_UNFREEZE` | — | empty | operator-only; may contain only `EPOCHS` |

### First / subsequent sessions

```bash
cd /kaggle/working
GITHUB_BRANCH=diagnosis-first \
GITHUB_REMOTE=https://github.com/<you>/ScientificLLM.git \
GITHUB_TOKEN=ghp_... bash ScientificLLM/run.sh
```

`run.sh` pulls the branch and calls `src/setup_claude_qwen.sh`, then
`exec python3 src/harness.py`. On startup the harness:

1. `sync.ensure_repo()` + `sync.pull_state()` before baseline checks.
2. `ensure_master()` restores harness-owned `train.py`/`analyze.py` from
   `lol-baseline/` and refreshes `CODE_MAP.md`.
3. `reset_if_harness_changed()` compares `train_hash()` with `harness.json`:
   if the **measurement recipe** changed, it archives only `controls/` and
   `noise/` (never `MASTER/run`) and records a `reset` ledger entry.
4. `ensure_baseline()` sees `epochs_done == 40` + `ckpt_ep20.pt` → **skips
   baseline retraining**. `ensure_noise()` migrates legacy floors and runs a
   `f20_e5` calibration only if none exists.
5. `init_memory()` seeds docs only if missing; **STOP is never deleted at
   session start** (`lab resume` is the only clear).
6. Writes `CLAUDE.md` from `prompt.build_manual()`, starts llama-server, and
   enters `session_loop`.

---

## Running a session

### As a notebook cell

```python
import os
os.environ["GITHUB_BRANCH"] = "diagnosis-first"
os.environ["GITHUB_REMOTE"] = "https://github.com/<you>/ScientificLLM.git"
os.environ["GITHUB_TOKEN"]  = "<your-PAT>"
!bash /kaggle/working/ScientificLLM/run.sh
```

### Stopping

- **`lab done "why"`** — writes `Runtime/agent_state/session_done` and
  `Runtime/lab/STOP` durably; survives new conversations and sessions. Only
  `lab resume` clears it.
- **`touch Runtime/lab/STOP`** — equivalent durable stop.
- **No substantive progress** — after `MAX_DOC_ONLY_ROUNDS` (1) consecutive
  doc-only rounds, or `NO_EXP_STOP_ROUNDS` (3) consecutive rounds with no new
  diagnosis/calibration/probe/confirm/belief/promote and no active training,
  the loop drains active training and exits (`doc_only_stop` / `no_exp_stop`
  ledger record).
- **Deadline / Ctrl-C** — loop exits 10 min before `HARNESS_HOURS`; `finally`
  runs `kill --all`, stops llama, and pushes state.

---

## Command reference (`lab`)

`lab` is a wrapper on `PATH` dispatching to `tools.COMMANDS` via
`src/harness.py`. Run `lab <cmd> --help` for exact flags.

| Command | Purpose |
|---|---|
| `lab status` | Master metrics, cards, calibrations, full-run σ, hooks, time left, unprobed exps, open beliefs, recent ledger |
| `lab summary` | Master metrics + worst-layer dynamics + recent analysis excerpts |
| `lab diagnose [master\|N\|RUN_DIR]` | **START HERE**: CPU analysis + Mechanism Card `D######` |
| `lab analyze [target]` | Same CPU report without emitting a card (`--no-hessian`, `--no-trajectory`) |
| `lab new N --why W` | Create `exp_N/` as a copy of master's editable code |
| `lab smoke N` | 2-epoch sanity run (`val_acc > 3%`) |
| `lab hyp new "claim" --diagnosis D#` | Register `H#` anchored to a Mechanism Card |
| `lab hyp set H# --status S [--ledger ID ...]` | Update H# status (evidence-gated) |
| `lab noise --from F --epochs E [--hook K=V]` | Calibrate paired probe floor for that exact horizon + hooks |
| `lab calibrate [--seeds 3]` | Measure full-run master seed σ |
| `lab probe T --why W --predict P --hyp H# --diagnosis D# ...` | Cheap paired probe (cached control, horizon-matched floor) |
| `lab confirm N --why W --predict P --hyp H# --diagnosis D# [--seeds 0,1]` | Full 40-epoch runs, **≥ 2 seeds always** |
| `lab promote N` | Statistically gated master ← `exp_N` |
| `lab done "why"` / `lab resume` | Durable STOP / operator clear |
| `lab compare`, `lab diff N`, `lab tail N`, `lab kill`, `lab wait` | Inspection / job control |

`python3 belief.py` (copied to the lab root) is a script, not a `lab` command:

```bash
python3 belief.py new B# "claim" prior P_PASS_IF_TRUE P_PASS_IF_FALSE \
    METRIC OP THRESHOLD --diagnosis D# [--hyp H#] [--note "justification"]
python3 belief.py test B# SEED RESULT_JSON
python3 belief.py show [B#]
```

### `lab diagnose` — the MEASURE step

Runs `analyze.py` on CPU (no GPU contention), writes
`Runtime/agent_state/analysis/<run>.json`, builds a compact (< 2600 chars),
content-addressed card `D######` in `Runtime/agent_state/diagnostics/`, and
records a `diagnosis` ledger entry. The card contains:

- **Convergence**: final/best val, 5-epoch val slope, `still_climbing`, last-3
  train-val gap, 10-epoch gap slope.
- **Calibration**: ECE, mean confidence, optimal temperature and ECE@T,
  correlation of head row norms with per-class accuracy.
- **Spectrum**: minimum stable-rank fraction (which layer/matrix), trajectory
  across checkpoints.
- **Gradient / sharpness**: gradient SNR, noise ratio, top Hessian eigenvalue,
  effective sharpness `λ_max · lr`.
- **Per-class**: worst classes, per-class gap std, confusion pairs.
- **Ranked mechanisms (M1–M5)**: each with its evidence, a **competing
  explanation**, a **discriminating test**, a predicted outcome, and a legal
  lever. If no pathology is detected, M0 says so explicitly rather than
  suggesting a knob sweep.

### `lab probe` — paired, horizon-calibrated

Flags: `--hyp H#` and `--diagnosis D#` are **required** and must refer to an
existing card and a hypothesis registered on that card; `--belief B#` (optional)
must also be registered on the same card. `--from` ∈ `{0,20,30}`, `--epochs`
1..10, `--seeds 0` by default, `--set` JSON config overrides, repeatable
`--hook KEY=VALUE`.

Precheck refuses if: no card/H#, H# or B# belongs to another card, no noise
calibration exists **for that exact `(from, epochs, hooks)`**, frozen config is
touched, target code fails syntax check, or target is identical to master with
no override/hook. It runs a cached (or newly measured) master control and the
candidate on the same seed and branch point, prints a per-epoch delta table,
and scores the last-3-epoch mean against `floor / sqrt(k)`.

### `lab noise` and `lab calibrate`

- `lab noise --from F --epochs E [--hook ...]` runs null probes (master vs
  master, different seeds) and stores a floor under `calibrations[f{F}_e{E}]`
  (or `..._<sig>` when hooks are active): `floor = max(2 * rms * SIGMA_UB80[n], 0.15)`
  for **one** seed. A `k`-seed probe mean is compared with `floor / sqrt(k)`.
- `lab calibrate [--seeds 3]` runs full 40-epoch master reference seeds
  (reusing cached ones keyed by `train_hash()`) and measures `full_run_sigma`
  (floored at 0.35). Full-run decisions use this σ, never a 5-epoch probe floor.

### `lab confirm` and `lab promote`

- `lab confirm N --why W --predict P --hyp H# --diagnosis D# [--seeds 0,1]
  [--hook ...]` refuses fewer than 2 distinct seeds and refuses an unregistered
  H#/D#. Early kill is OFF by default (`KILL_CONFIRM=0`). Each seed records a
  `confirm` ledger entry with recipe hash, hook signature, status, Δ and Δgap;
  `reconcile_confirms()` emits a `confirm_summary` only when ≥ 2 **completed**
  seeds of the identical recipe exist and zero killed/crashed runs.
- `lab promote N` applies the full diagnosis-first gate (see
  [The measurement model](#the-measurement-model)). On success it archives old
  master to `Runtime/lab/history/<ts>/`, copies the editable code and one best
  full run into `master/run/`, writes `MASTER/HOOKS` with the adopted hooks,
  refreshes `CODE_MAP.md`, and records a `promote` ledger entry.

---

## The measurement model

### 1. Paired controls and hook isolation

A probe compares candidate vs cached master control at the same branch point,
seed and hook signature. Control dirs are keyed by
`{code_hash(MASTER)}_{train_hash()}_f{from}_e{epochs}_s{seed}_{sig}`, where
`code_hash` covers editable files + `train.py`/`analyze.py` + frozen policy,
and `sig` encodes `--hook` / adopted `MASTER/HOOKS`. Hooked runs are never
compared to plain controls.

### 2. Horizon-matched probe floor

```
floor = max(2 * rms * SIGMA_UB80[n], 0.15)       # for ONE seed
k-seed mean threshold = floor / sqrt(k)
```

`SIGMA_UB80` inflates the measured RMS for small `n` (e.g. 1.5 at `n=6`).
The floor for `f20_e5` is **only** applied to `from 20, epochs 5` probes with
the same hooks; `lab probe` precheck refuses an uncalibrated horizon.

### 3. Full-run σ and multiplicity adjustment

Full-run decisions derive from `lab calibrate`:

```
thr = max(0.35, 2.5 * full_run_sigma / sqrt(k_seeds) * (1 + 0.25 * log2(1 + n_tests)))
```

`n_tests` is the number of distinct hypotheses tested since the last reset or
promotion. Until ≥ 3 reference seeds exist, σ is conservative.

### 4. Gap tolerance and killed runs

- `Δgap = candidate_gap - master_gap` over the last 3 epochs must be
  `≤ GAP_TOL = 0.5` for any positive claim; otherwise the verdict says
  *"a fit gain, not generalisation"*.
- Early kill is OFF for `confirm`. For cheap probes it requires `allow_kill` and
  refuses to kill a curve whose last epoch gained `> 0.5` pts. **A killed or
  crashed run is never evidence**: it cannot confirm, refute, or promote.

### The decision tree

```
lab diagnose -> D# (Mechanism Card)
  -> >=2 competing explanations + discriminating prediction
  -> lab hyp new "claim" --diagnosis D# -> H#
  -> python3 belief.py new B# ... --diagnosis D# --hyp H#   (BEFORE result)
  -> lab noise (if horizon/hooks uncalibrated)
  -> lab probe T --hyp H# --diagnosis D# [--hook K=V]
       |Δ| <= floor/√k        -> within noise  (inconclusive)
       Δ < -floor/√k          -> worse         (drop / sharpen theory)
       Δ > floor/√k, Δgap<=.5 -> candidate for confirm
       Δ > floor/√k, Δgap>.5  -> fit gain      (do not confirm)
  -> lab confirm N --hyp H# --diagnosis D# --seeds 0,1  (>=2 completed seeds)
  -> belief.py test B# SEED result.json  (once per seed)
  -> lab promote N   [H# + D#, >=2 completed seeds, 0 killed,
                      mean Δ > thr, mean Δgap <= +0.5, no REFUTED belief]
```

---

## The diagnostic cycle

Enforced by `prompt.build_system_prompt()` and `prompt.build_manual()` and
gated in `tools.py` / `belief.py` / `promote.py`:

1. **MEASURE** — `lab status`, then `lab diagnose`. Read the Mechanism Card and,
   when needed, the full report in `agent_state/analysis/` and
   `master/run/dynamics.jsonl`. Diagnostic data is intentionally readable.
2. **HYPOTHESISE** — state ≥ 2 competing explanations for the measurement and
   name an observable on which they predict different results. Theory suggests
   hypotheses; it is never evidence. Prefer a legal harness hook
   (`--hook KEY=VALUE`) or one theory-backed config/model change over a sweep.
3. **REGISTER BEFORE ANY RESULT** — `lab hyp new "claim" --diagnosis D#` and
   `python3 belief.py new B# "claim" prior P_T P_F METRIC OP THRESHOLD
   --diagnosis D# --hyp H# --note "..."`. Justify both priors in one line.
   `ESTABLISHED`/`REFUTED` require ≥ 2 distinct seeds.
4. **TEST** — calibrate the exact horizon/hooks if needed (`lab noise`), then
   `lab probe` or `lab confirm` (≥ 2 seeds). One result per seed:
   `python3 belief.py test B# SEED result.json`.
5. **UPDATE** — only `belief.py` writes belief status. Cite the code version and
   settings printed by `belief.py` when calling something a fact in `facts.md`.
   Only `lab promote N` changes master.

If the card shows no pathology and competing explanations cannot be separated,
say so and use `lab done "why"` with the open questions in `facts.md` /
`NEXT.md` — do not sweep hyperparameters or churn docs.

---

## The session model

A **session** is one `src/harness.py` process, running rounds until the
deadline, durable STOP, `ROUND_MAX_STALE`, `MAX_DOC_ONLY_ROUNDS`, or
`NO_EXP_STOP_ROUNDS`.

**Progress vs doc churn**: `substantive_mark()` is a hash of substantive ledger
records (`SUBSTANTIVE_KINDS`: `diagnosis`, `calibration`, `probe_started`,
`probe`, `confirm`, `confirm_summary`, `promote`, `belief_new`, `belief_test`,
`reset`) plus the list of Mechanism Card filenames. `doc_mark()` covers
`NEXT.md`, `facts.md`, `memory.md`, `hypotheses.json`, `CODE_MAP.md`. Doc edits
alone count as `doc_only`, not as experiments; `doc_only >=
MAX_DOC_ONLY_ROUNDS` (1) stops the session, and `noexp >= NO_EXP_STOP_ROUNDS`
(3) stops after draining active training. Any substantive record or active
training resets the no-exp counter. Tests: `src/test_session_loop.py`.

**Conversation resume** (`HARNESS_N_ROUNDS_BEFORE_RESET`):

| Value | Behaviour |
|---|---|
| `-1` | One long session, never reset, no per-round caps (`SESSION_MAX_TURNS = 200`). |
| `1` (default) | Nominally new conversation each round, but a productive conversation stays warm. Reset only on `stale > 0`, empty resume, or `ctx > CTX_RESET_THRESHOLD` (200k). |
| `N > 1` | Up to `N` rounds per conversation; productive conversations still stay warm. |

**Per-round caps**: `ROUND_TURNS = 150`, `ROUND_TOOLS = 60`,
`ROUND_WALL_S = 3600`, `ROUND_MAX_STALE = 3`.

**What the agent sees**: (1) built-in system prompt + `prompt.build_system_prompt()`
via `--append-system-prompt`, (2) `CLAUDE.md` auto-loaded from cwd (generated
from `prompt.build_manual()`), (3) conversation history if `--resume`, (4) the
ephemeral brief from `prompt.build_brief()` (`lab status` → `lab diagnose`, no
memory-digest ritual). Everything else is fetched via `lab` and file reads.

**Durable STOP**: `session_done()` checks `agent_state/session_done`,
`Runtime/lab/STOP`, and a matching `session_done` ledger record. It is checked
in both engines and by `promote.decide`, and is **never** deleted at session
start; only `lab resume` clears it.

---

## Persistence across sessions

`sync.py` force-adds a curated subset of `Runtime/` and pushes after every
productive round and at session end (`pull_state()` does
`git checkout -B <branch> --track origin/<branch>` + `git reset --hard`).

| Category | Survives | Notes |
|---|---|---|
| Knowledge | `facts.md`, `memory.md`, `NEXT.md`, `CODE_MAP.md`, `CLAUDE.md`, `MEMORY_DIGEST.md` (stub pointer to Cards) | ~10 KB; doc edits are not progress |
| Evidence | `agent_state/diagnostics/D######.json`, `agent_state/analysis/*.json` | Mechanism Cards + full CPU reports |
| Registry | `agent_state/ledger.jsonl`, `hypotheses.json`, `beliefs.json`, `noise.json` | Priors, posteriors, calibrations, σ |
| Baseline | `master/{config,model,engine,data,train,analyze}.py`, `master/HOOKS`, `master/run/{metrics.json,dynamics.jsonl,CODE_HASH,state.pt,ckpt_ep20.pt,ckpt_ep30.pt}` | ~135 MB one-time; skips 24-min retrain; **never wiped** by `reset_if_harness_changed()` |
| Experiments | `exp_*/{config,model,engine,data}.py`, `WHY.txt`, `runs/*/{metrics.json,CODE_HASH,HOOKS,KILLED}` | No non-master `.pt` |
| Controls / noise / probes | `controls/*/`, `noise/*/`, `probes/*/` metrics + hashes + HOOKS + `code.diff` | Cache hits and reproducibility |
| STOP | `agent_state/session_done`, `lab/STOP`, `agent_state/train_times.jsonl` | Durable stop + job durations |
| Conversation | `claude-qwen/claude-config/projects/**`, `agent_state/session.json` | `--resume <sid>` (bonus, not required) |

**Does NOT survive**: GGUF model, llama-server / claude binaries, llama.cpp
build tree, CIFAR-100, non-master `.pt`, `agent_state/claude.jsonl`, logs.

---

## Configuration reference

### `Runtime/lab/master/config.py` — frozen constants

Rejected by `probe --set`, refused by `precheck`, and included in `code_hash` /
`train_hash`: `DATA_DIR`, `IMAGE_SIZE`, `NUM_CLASSES`,
`TRAIN_IMAGES_PER_CLASS`, `VAL_IMAGES_PER_CLASS`, `BATCH_SIZE`, `EPOCHS`,
`WEIGHT_DECAY`, `JITTER`, `MIXUP_ALPHA`, `CUTMIX_ALPHA`, `MIXUP_PROB`,
`MIXUP_SWITCH_PROB`, `LABEL_SMOOTHING`, `STOCHASTIC_DEPTH`, `MLP_DROPOUT`,
`ATTENTION_DROPOUT`, `DECAY_NORM_WEIGHTS`. `HARNESS_UNFREEZE=EPOCHS` (operator
only) removes `EPOCHS` from the frozen set.

### Legal harness hooks (`--hook KEY=VALUE`)

| Hook | Environment variable | Accepted values | Mechanism |
|---|---|---|---|
| `EMA_DECAY` | `HARNESS_EMA_DECAY` | `(0.5, 1.0)`, e.g. `0.995` | Exponential moving average of weights |
| `SWA_START` | `HARNESS_SWA_START` | integer `1..40`, e.g. `30` | Stochastic weight averaging from epoch |
| `TTA` | `HARNESS_TTA` | `1` | Test-time augmentation evaluation |
| `LOGIT_ADJUST` | `HARNESS_LOGIT_ADJUST` | `auto` | Val-fit temperature + class bias |

Adopted hooks are written to `MASTER/HOOKS` on promotion, carried in every
run's `HOOKS` file, in `metrics.json`, in `belief.py`'s `code_version`, and in
the control/noise keys.

### `src/utils.py` — harness constants

| Constant | Default | Meaning |
|---|---|---|
| `EPOCHS` / `BRANCH_EPOCHS` | `40` / `(20, 30)` | full-run length; valid `--from` (plus `0`) |
| `MAX_PROBE_EPOCHS` / `NOISE_SEEDS` | `10` / `6` | max probe horizon; default null-probe count |
| `SIGMA_UB80` | `{3:2.5, 4:2.0, 5:1.7, 6:1.5, 7:1.4, 8:1.3, 10:1.2}` | 80% σ upper bound |
| `GAP_TOL` / `MIN_CONFIRM_SEEDS` | `0.5` / `2` | max gap widening; confirm seed floor |
| `KILL_FROM_EPOCH` / `KILL_PATIENCE` / `KILL_MARGIN` | `30` / `4` / `1.5` | late, conservative probe kill |
| `KILL_CONFIRM` / `KILL_PROBES` | `0` / `0` (env `HARNESS_KILL_*`) | early kill off by default |
| `JOB_LIMIT_S` / `HOURS` | `7200` / `12` | per-job cap; session budget |
| `NO_EXP_STOP_ROUNDS` / `MAX_DOC_ONLY_ROUNDS` | `3` / `1` | no-progress stops |
| `ROUND_TURNS` / `ROUND_TOOLS` / `ROUND_WALL_S` | `150` / `60` / `3600` | per-round caps |
| `ROUND_MAX_STALE` / `SESSION_MAX_TURNS` | `3` / `200` | stale stop; single-session cap |
| `CTX_RESET_THRESHOLD` / `CARD_MAX_CHARS` | `200_000` / `2600` | conversation reset; Mechanism Card cap |

### Paths (`src/utils.py`, single source of truth)

`W` (`HARNESS_WORK` or `/kaggle/working`), `REPO = W/ScientificLLM`, `SRC`,
`MASTER_SRC = REPO/lol-baseline`, `RUNTIME = REPO/Runtime`,
`ROOT = RUNTIME/lab`, `MASTER`, `STATE = RUNTIME/agent_state`, `KEEP`,
`LAUNCHER`, `LEDGER`, `HYP`, `BELIEFS`, `DIAGNOSTICS`, `ANALYSIS`, `NOISE_FILE`,
`DONE`, `FACTS`, `MEMORY`, `NEXT`, `CODE_MAP`. The agent's cwd is `ROOT` and
`ROOT/agent_state` symlinks to `STATE`; derive paths from constants, never
hard-code them.

---

## Files in `Runtime/`

| File | Written by | Purpose | Survives? |
|---|---|---|---|
| `lab/facts.md`, `lab/memory.md`, `lab/NEXT.md` | agent | Current state, append-only log, next action | ✅ |
| `lab/CLAUDE.md`, `lab/CODE_MAP.md` | `main()` / `ensure_master` | Generated manual and symbol map | ✅ |
| `lab/belief.py` | `ensure_belief_script` | Copy of `src/belief.py` | regenerated |
| `lab/STOP` | `lab done` / user | Durable stop | ✅ |
| `agent_state/diagnostics/D######.json` | `lab diagnose` | Mechanism Cards (evidence anchor) | ✅ |
| `agent_state/analysis/*.json` | `lab analyze` / `lab diagnose` | Full CPU diagnostic reports | ✅ |
| `agent_state/ledger.jsonl` | every `lab` command + `belief.py` | Append-only event log | ✅ |
| `agent_state/hypotheses.json` | `lab hyp new/set`, `link_hyp` | H# registry (anchored to D#, auto-linked ledger) | ✅ |
| `agent_state/beliefs.json` | `belief.py` | Priors, criteria, per-seed posteriors, status | ✅ |
| `agent_state/noise.json` | `lab noise`, `lab calibrate` | Horizon/hook floors + full-run σ | ✅ |
| `agent_state/harness.json` | `reset_if_harness_changed` | Harness + `train_hash` stamp | ✅ |
| `agent_state/session_done`, `train_times.jsonl` | `mark_done`, `run_jobs` | Durable STOP, job durations | ✅ |
| `agent_state/session.json`, `deadline.json`, `settings.json` | harness | Resume target, deadline, permissions | ✅ (settings regenerated) |
| `agent_state/claude.jsonl` | `run_claude` | Raw JSON stream audit | ❌ (too big) |
| `claude-qwen/claude-config/projects/**` | claude-code | The conversation | ✅ |

---

## Extending the harness

1. **Add a `lab` subcommand**: write `cmd_foo(argv)` in `src/tools.py`, register
   it in `COMMANDS`, update this README's command reference.
2. **Add a diagnostic quantity**: extend `lol-baseline/analyze.py` (stdlib JSON
   out), then `src/diagnose.py` `extract_metrics` and `derive_mechanisms` so the
   Mechanism Card surfaces it with a competing explanation and discriminating
   test. Note: changes to `analyze.py` change `train_hash()` and invalidate
   controls/noise — never `MASTER/run`.
3. **Add a legal hook**: add to `HOOK_KEYS` in `src/utils.py`, implement in
   `lol-baseline/train.py`, validate in `tools.parse_hooks`, document here.
   Hooks are automatically included in `code_version`, control keys and
   `MASTER/HOOKS`.
4. **Add a durable file**: add a `Path` constant in `src/utils.py`, add it to
   `sync.INCLUDE_FILES` or `INCLUDE_GLOBS`, update the persistence tables.
5. **Change scoring/session rules**: update `utils.py`, the relevant tests, and
   [The measurement model](#the-measurement-model) /
   [The session model](#the-session-model) in this README in the same round.

---

## Troubleshooting

### Baseline re-runs (24 min wasted)

`ensure_baseline()` retrains only if `master/run/metrics.json` has
`epochs_done != 40` or `ckpt_ep20.pt` is missing. `reset_if_harness_changed()`
**never** deletes `MASTER/run`; it only moves `controls/` and `noise/` when
`train_hash()` changes (i.e. `train.py`, `analyze.py`, frozen policy or
`HOOK_KEYS` changed). Check `Runtime/agent_state/harness.json` and the `reset`
ledger record.

### `lab probe` / `lab confirm` refuses: "not a Mechanism Card"

Run `lab diagnose` first, then register `lab hyp new "claim" --diagnosis D#`
and `python3 belief.py new ... --diagnosis D#`. The `--hyp` and `--diagnosis`
must match the card the hypothesis was registered on.

### `lab probe` refuses: "no paired noise calibration"

Calibrate the exact horizon and hooks you intend to probe:
`lab noise --from 20 --epochs 5 [--hook KEY=VALUE]`. A 5-epoch floor is never
reused for another horizon or for hooked runs.

### A confirm was killed or crashed

Killed/crashed runs are not evidence and cannot confirm, refute, or promote.
Early kill is OFF for confirm by default (`KILL_CONFIRM=0`); set
`HARNESS_KILL_CONFIRM=0` explicitly if you had enabled it. Re-run the recipe
until ≥ 2 distinct completed seeds exist.

### STOP is set but I want the agent to continue

`lab resume` (or remove `Runtime/agent_state/session_done` and
`Runtime/lab/STOP`). STOP is intentionally durable across conversations.

### `--resume` starts a fresh conversation every round

Check `agent_state/session.json`, the corresponding
`claude-config/projects/-kaggle-working-lab/<sid>.jsonl`, and
`agent_state/claude.jsonl` for resume errors. Knowledge still survives via
Mechanism Cards, `lab status` and `NEXT.md`.

### `lab` command not found

`ensure_lab_wrapper()` installs `/usr/local/bin/lab` then `$W/bin/lab`. Add
`$REPO/Runtime/claude-qwen/bin` to `PATH` if neither is writable.

### `git push` rejected

Usually a concurrent push or expired token: `git pull --rebase origin
<branch>` and retry, or refresh `GITHUB_TOKEN`.

---

## FAQ

**Q: Why Mechanism Cards instead of a memory digest?**
A: Compressing `memory.md` into `MEMORY_DIGEST.md` burned whole rounds on doc
churn while withholding the actual measurements. A `D######` card is generated
by the instrument in one CPU pass, is content-addressed, and contains both the
numbers and the competing explanations needed to design the next test.

**Q: Why are hooks used instead of letting the agent edit `train.py`?**
A: EMA, SWA, TTA and logit adjustment are legitimate mechanism interventions,
but letting an agent edit the training loop makes results non-comparable and
can silently invalidate cached controls. Harness-owned hooks keep the
measurement recipe auditable, keyed and reversible.

**Q: Why does `lab confirm` always need ≥ 2 seeds?**
A: A single 40-epoch seed cannot separate a real gain from seed noise or a
late crossover. The promotion threshold is derived from measured full-run σ and
adjusted for the number of hypotheses tested; one seed was the single largest
source of false "discoveries" in the old harness.

**Q: Why is a killed run not a refutation?**
A: Early termination is a compute-saving decision made from a partial curve;
the old harness killed runs that were still climbing 1–3 pts/epoch and then
cited them as refuted. Compute safety is not falsification.

**Q: Why not reuse the 5-epoch probe floor for confirm?**
A: A 5-epoch paired delta has a different variance from a 40-epoch absolute
comparison across seeds. `lab calibrate` measures full-run σ on master; probes
and full runs use their own matched calibrations.

**Q: Can the agent edit the harness?**
A: No. `write_settings()` denies editing `src/*`, `train.py`, `analyze.py` and
sealed paths, and intentionally allows reading diagnostic data. Editable files
are `exp_N/{config,model,engine,data}.py`.

**Q: What's the difference between `master/` and `lol-baseline/`?**
A: `lol-baseline/` is the canonical template (source-controlled); `master/` is
the current best recipe plus its run artifacts in `Runtime/`, updated only by
`lab promote` and preserved across sessions by `sync.py`.

---

## For Claude Code: README maintenance contract

This README is the contract between code, current session, and future sessions.
If code and README disagree, fix the README immediately, even if it is not the
task you were given.

**Update this README in the same round when you**:

- add/rename/remove a `lab` subcommand → [Command reference](#command-reference-lab)
- change a default or threshold in `src/utils.py` → [Configuration reference](#configuration-reference)
- change a scoring rule (probe verdict, gap tolerance, promotion, σ, floor) → [The measurement model](#the-measurement-model)
- change the session/round model → [The session model](#the-session-model)
- change `sync.py` `INCLUDE_FILES` / `INCLUDE_GLOBS` / `EXCLUDE_GLOBS` → [Persistence across sessions](#persistence-across-sessions)
- add/remove a file in `Runtime/` → [Files in `Runtime/`](#files-in-runtime)
- add/remove a module in `src/` → [Architecture](#architecture)
- change prompts or `CLAUDE.md` contract → [The session model](#the-session-model)

**Rules**

1. Keep the "Last updated" line current.
2. **Do not paste metric numbers into this README.** Numbers live in
   `facts.md`, `memory.md`, `NEXT.md`, Mechanism Cards and `ledger.jsonl`.
3. Keep tables in sync with `tools.COMMANDS`, `utils.py` and `sync.py`.
4. Do not delete sections; replace obsolete content with a short
   "Deprecated — see <link>" note so anchors stay valid.
5. Do not spend more than ~5 tool calls on a README update; fix drift in the
   round you notice it.

**Cheap drift check**

```bash
python3 -c "import sys; sys.path.insert(0,'src'); import tools; print(sorted(tools.COMMANDS))"
grep -E "^(ROUND_|SESSION_|CTX_RESET|KILL_|GAP_|MIN_CONFIRM|JOB_|HOURS|EPOCHS|BRANCH_|MAX_PROBE|NOISE_|MAX_DOC|NO_EXP)" src/utils.py
python3 -c "import sys; sys.path.insert(0,'src'); import sync; print(sync.INCLUDE_FILES); print(sync.INCLUDE_GLOBS)"
```

**Never claim in this README**: a specific run's metric, a path absent from
`utils.py`, a command absent from `tools.COMMANDS`, or behavior absent from
`setup_claude_qwen.sh`.

---

*End of README.*
