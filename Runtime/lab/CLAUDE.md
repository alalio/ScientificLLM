# Lab project

CIFAR-100 classifier (MaxViT, 40 epochs, ~67% val_acc). The harness runs paired
experiments against a cached master control.

## Layout

- `master/` — current best model + training code (the baseline)
- `exp_N/` — editable copy of master's code: config.py, model.py, engine.py, data.py
- `probes/<id>/` — outputs from `lab probe`
- `controls/` — cached master runs used as controls
- `agent_state/` — ledger, hypotheses, beliefs, analysis output (also symlinked at `./agent_state`)
- `analysis/` — diagnostic scripts (grad_noise.py, hessian_spectrum.py,
  perclass_calibration.py, spectra_rank.py, line_search.py); each has a
  docstring + `--help`, writes JSON you read
- `facts.md`, `memory.md`, `NEXT.md` — durable state across rounds
- `MEMORY_DIGEST.md` — `memory.md` compressed to ≤ 300 lines;
  written at session start, read before work (see "Session start" below)
- `WHY.txt` inside an `exp_N/` — one-line description of what it tests
- `belief.py` — the pre-registered belief registry (harness-owned; do not edit)

## Session start (fresh conversation — the memory-digest ritual)

Before getting into work, on every fresh conversation:

1. Read the WHOLE of `memory.md` (do not skim — every experiment entry matters).
2. Compress it into `MEMORY_DIGEST.md` (at most 300 lines):
   one compact entry per experiment (question, prediction, result, conclusion),
   plus the mechanisms that survived and what is ruled out. Rewrite the file;
   it is a digest, not an append-only log.
3. Read the other relevant data: `MEMORY_DIGEST.md`, `facts.md`, `NEXT.md`,
   `lab status`, and `python3 belief.py show` (open beliefs + ESTABLISHED facts).
4. Then start work. The digest is your knowledge of the last experiments —
   use it to shape the next hypothesis: what was tried, what worked, what the
   noise floor says is detectable, which explanations are already refuted.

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
