# Lab project

CIFAR-100 classifier (MaxViT, 40 epochs, ~67% val_acc). The harness runs paired
experiments against a cached master control.

## Layout

- `master/` — current best model + training code (the baseline)
- `exp_N/` — editable copy of master's code: config.py, model.py, engine.py, data.py
- `probes/<id>/` — outputs from `lab probe`
- `controls/` — cached master runs used as controls
- `agent_state/` — ledger, hypotheses, beliefs, analysis output (also symlinked at `./agent_state`)
- `analysis/` — diagnostic scripts, each with a docstring + `--help`, writing
  JSON you read. Harness-provided (refreshed from `src/analysis/` at every
  session start, like `belief.py` — do not edit the canonical copies):
  `errors.py` (`lab errors`), `curves.py` (`lab curve`), `frontier.py`
  (`lab frontier`). You may add your own scripts alongside them.
- `knowledge.json` (in agent_state) — **K, the canonical learned state (your
  "weights")**: model biases, problem structure, mechanisms, ruled-out, open
  questions, loss history. Update it with `lab know`; it persists across resets.
- `theory.md` — a RENDERED VIEW of K (do not hand-edit; `lab know` regenerates it).
- `findings.json` — measured observations; the only legal parent of a hypothesis.
- `facts.md`, `memory.md`, `NEXT.md` — auxiliary notes across rounds.
- `WHY.txt` inside an `exp_N/` — one-line description of what it tests
- `belief.py` — the pre-registered belief registry (harness-owned; do not edit)

## Session start (fresh conversation — load your weights)

K (knowledge.json) IS your learned state and it persisted across the reset. On a
fresh conversation, load it and derive the next step from it — do not start over:

1. `lab know show` (K: model biases, problem structure, mechanisms, ruled-out,
   open questions) and `lab loss` (is the unexplained-error loss falling?).
2. `lab next` — the most-informative next action, derived from K. Do the top one
   unless you can justify otherwise.
3. `lab status`, `lab dashboard`, `python3 belief.py show` for the live numbers.
4. Then act; at the end UPDATE K with `lab know ...` (not freeform prose).
(`facts.md`/`memory.md`/`MEMORY_DIGEST.md` are optional auxiliary notes, ≤
300 lines; K + theory.md are the source of truth.)

## Commands (`lab <cmd>`)

- `lab status` — master metrics, noise floor, time left, recent experiments, unprobed exps, open beliefs
- `lab summary` — master metrics + worst layers from dynamics
- `lab new N --why W` — create exp_N as a copy of master; record what it tests
- `lab smoke N` — 2-epoch sanity check (val_acc > 3%)
- `lab analyze [master|N|RUN_DIR]` — CPU analysis of a run
- `lab hyp new "claim"` — register a hypothesis, returns H#
- `lab hyp set H# --status S [--ledger ID ...]`
- `lab probe T --why W --predict P --hyp H# [--belief B#] [--from 20] [--epochs 5] [--seeds 0,1] [--set JSON]`
  (`--hyp` must already be registered — precheck refuses otherwise)
- `lab noise` — re-measure the probe noise floor
- `lab confirm N --why W --predict P [--hyp H#] [--seeds 0,1|auto]` — full run
- `lab promote N` — master <- exp_N
- `lab errors [--images 5000]` — MEASURE framework 3: error structure + data
  ceiling from the existing checkpoints (top-k, superclass concentration, NCM,
  CKA, val noise audit) → `agent_state/analysis/errors.json` (CPU, ~5-10 min)
- `lab curve [--fracs 0.25,0.5] [--short 10,20] [--target 90]` — MEASURE
  framework 1: learning-curve scaling (power-law fit: asymptote, budget for
  the target, slope at ep40) → `agent_state/analysis/curves.json` (GPU, ~35 min)
- `lab frontier [--aug 0.25,0.5,1,2] [--wd 0.01,0.1,0.5] [--extra JSON]` —
  MEASURE framework 2: regularization factorial (aug × weight-decay grid, each
  cell a 5-epoch paired probe from ep20) → Pareto front + peak →
  `agent_state/analysis/frontier.json` (GPU, ~30-45 min). (aug 0 crashes timm
  Mixup; use a small value like 0.1 for near-no-aug.)

## v2 loop (knowledge, structure, significance) — see the system prompt

- `lab dashboard [N]` — the evidence tensor (dynamics, gap, calibration,
  per-class, loss-landscape, significance) in one view; read it, update K.
- `lab finding new "obs" --source S [--metric k=v]` — register a measured finding (F#).
- `lab know bias|problem|mechanism|ruleout|ask|resolve` — update K (your weights).
- `lab next` / `lab loss` — the derived next action / the learning curve.
- `lab landscape [N] [--hessian]` (and `lab calib|gradnoise|hessian`) — loss-landscape probes.
- `lab significance N [--against master]` — per-sample McNemar + val bootstrap (eval-noise).
- `lab crash show|resolve` · `lab issue new "..."` · `lab propose-unfreeze KNOB --why`
  · `lab verify-master` — fix-and-rerun crashes, flag harness bugs, negotiate a
  frozen knob, check master provenance.

## Measurement frameworks — "why not 90%?" (run them in order 3 → 1 → 2)

They decompose the gap into **representation/data × budget × knobs** with no
overlap; each separates ≥ 2 competing hypotheses you can register and TEST.
They are MEASURE steps, not tuning: read their JSON, register a belief per
hint (`python3 belief.py new ...`), and let a frontier/curve winner through
the normal probe → confirm → promote path only.

| order | command | question | axis | decides |
|---|---|---|---|---|
| 1st | `lab errors` | where does the error live? is 90% even measurable? | head / features / data | optimization vs capacity vs data ceiling |
| 2nd | `lab curve` | is 90% reachable with more budget? | time / data | budget vs recipe ceiling |
| 3rd | `lab frontier` | is the gap variance or bias? | regularization knobs | fixable-knob vs structural |

Decision rules (hints in the JSONs — register a belief, don't conclude):
- `errors`: top-10 ≥ 90 and NCM ≫ head → **H-head** (information is in the
  features; the head/optimisation binds). top-10 ≈ top-1 and NCM ≈ head →
  **H-representation** (features can't separate the classes). A large
  consistently-wrong top-loss tail → **H-data-ceiling** (the measurable
  ceiling is below the target regardless of recipe).
- `curve`: still rising at ep40 and the fit needs B* budget → **H-budget**
  (recipe fine, budget binding). Asymptote below the target → **H-ceiling**
  (no budget reaches it; recipe/capacity binding).
- `frontier`: peak cell beats the master cell by > floor → **H-variance**
  (the gap is memorisation; knobs mis-set). train_clean caps across the grid
  → **H-bias** (optimisation binding; no regularisation helps). Peak at the
  master cell, knobs only trade bias for variance → **H-knobs-exhausted**
  (structural).
Note: `lab frontier` sweeps knobs that are policy-frozen for `lab probe --set`
(MIXUP_ALPHA, CUTMIX_ALPHA, JITTER, WEIGHT_DECAY, ...). The frontier is a
harness-owned measurement; promoting a winning cell still needs the normal
path, i.e. the operator unfreezing the knob first.

## Beliefs (`python3 belief.py`, harness-owned)

- `python3 belief.py new B# "claim" prior P_PASS_IF_TRUE P_PASS_IF_FALSE metric ">" threshold --note "why each probability"`
  — REGISTER before looking at any result.
- `python3 belief.py test B# SEED result.json` — record one seed's result; your
  script writes the metric into the JSON. Only belief.py sets the status.
- `python3 belief.py show [B#]` — all beliefs with posteriors.
- Status: `open` → `inconclusive` | `ESTABLISHED` (posterior ≥ 0.95) | `REFUTED` (≤ 0.05).
  Call something a fact only if it is ESTABLISHED, and state the code version
  and settings it was measured on (belief.py prints both).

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
