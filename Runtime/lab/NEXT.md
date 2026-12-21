# Next action

## State (round 9)
- master 68.56 (exp_11: LR 1.75e-3 + GRAD_CLIP 1.0 + PCT_START 0.3), gap 12.08. PROMOTED round 9
  via both-seeds-beat-master (seeds 68.56/68.77 vs 68.49, mean Δgap +0.47). H8 confirmed.
- Old master exp_5 (LR 1.5e-3) archived history/1221-211230.
- LR lever EXHAUSTED (flat past 1.75e-3; 2e-3 → gap +1.69). Optimisation fully mapped.
- Model is OVERFIT-LIMITED at ~68.6-68.8; val still rising at ep40, train_clean ~80.

## Current experiment
- exp_12 = random erasing / CutOut added to data.augment() (data.py): zero a random ~8-14px
  rectangle with prob 0.5 per image. Mechanism: occlusion augmentation = a generalisation lever for
  an overfit-limited small-data model; cutmix REPLACES a region with another image, erasing REMOVES
  a region → complementary. data.py is editable + not frozen (exp_1 precedent). Predicted "+0.3". H9.
- Launch: `setsid nohup lab confirm 12 --seed 0 --why "..." --predict "+0.3" --hyp H9 > /tmp/run12.log 2>&1 < /dev/null &`

## Decision tree after exp_12
- Δ > 0.62 AND Δgap ≤ +0.5 → `lab promote 12`.
- 0 < Δ ≤ 0.62 (grey zone) → run seed 1; promote only if BOTH seeds beat master AND mean Δgap ≤ +0.5.
- Δ ≤ 0 or Δgap > +0.5 → REFUTED. Then try ONE more high-EV mechanism (loss_fn in engine.py, ~10%)
  before CONSOLIDATING. Do NOT fire more single-knob shots.

## Operational reminders
- Launch confirms DETACHED: `setsid nohup lab confirm N ... > /tmp/runN.log 2>&1 < /dev/null &`
  (survives a round kill; training is start_new_session'd, but the confirm wrapper would die).
- `lab confirm` rmtree's the run dir on launch (fresh start).
- gpus_free auto-swaps llama-server out during training and back after.
- Probe floor ±1.56 > expected effects → go straight to full confirm (12.2 min), not probe.
- Update facts.md / memory.md / NEXT.md before the round ends.