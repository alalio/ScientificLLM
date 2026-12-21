# Next action

## State (round 6)
- master 68.49 (exp_5: LR 1.5e-3 + GRAD_CLIP 1.0 + PCT_START 0.3), gap 11.60. PROMOTED round 2.
- 4 straight losses after the win: exp_6 (PCT_START 0.2, -1.0), exp_7 (ATTN_SCALE False, KILLED
  ep25 underfit), exp_8 (HEAD_DIM 16, -0.1/+1.42 gap), exp_9 (BN_MOMENTUM 0.1, -0.41/+0.74).
- Model is OVERFIT-LIMITED at ~68.5-68.7; every single-knob deviation hurts. Near a well-tuned
  optimum. LR / PCT_START / ATTN_SCALE / HEAD_DIM / GRAD_CLIP / BN_MOMENTUM / input-norm all
  EXHAUSTED (see facts.md candidate pool).

## Current experiment
- exp_10 = AdamW betas (0.9, 0.999)→(0.9, 0.95) via engine.py. The LAST optimisation lever
  (where the exp_5 win came from): run is 2320 steps, beta2=0.999 (window ~1000) is still
  warming up for much of it; beta2=0.95 forms the 2nd moment faster → better convergence.
  GRAD_CLIP 1.0 guards instability. Predicted "+0.3". H7.
- Launch: `setsid nohup lab confirm 10 --seed 0 --why "..." --predict "+0.3" --hyp H7 > /tmp/run10.log 2>&1 < /dev/null &`

## Decision tree after exp_10
- Δ > 0.62 AND Δgap ≤ +0.5 → `lab promote 10`.
- 0 < Δ ≤ 0.62 (grey zone) → run seed 1; promote only if BOTH seeds beat master (rule allows
  small consistent wins) AND mean Δgap ≤ +0.5.
- Δ ≤ 0 or Δgap > +0.5 → REFUTED. Then CONSOLIDATE: the model is at its ceiling.
  Do NOT keep firing single-knob shots (4 losses straight). Options:
  (a) confirm master seed 1 to document robustness, and/or
  (b) stop and leave master at 68.49 (a solid +1.54 over the original 66.95).

## Operational reminders
- Launch confirms DETACHED: `setsid nohup lab confirm N ... > /tmp/runN.log 2>&1 < /dev/null &`
  (survives a round kill; training is start_new_session'd, but the confirm wrapper would die).
- `lab confirm` rmtree's the run dir on launch (fresh start).
- gpus_free auto-swaps llama-server out during training and back after.
- Probe floor ±1.56 > expected effects → go straight to full confirm (12.2 min), not probe.
- Update facts.md / memory.md / NEXT.md before the round ends.
