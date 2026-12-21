# Lab project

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
