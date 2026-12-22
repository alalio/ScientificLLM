# Next action

## Round 13 — CONSOLIDATION VERIFIED, do not fire experiments
I re-read every master file (config/engine/model/data/train.py) and the run dynamics, and
independently re-derived the ceiling. CONFIRMED: no remaining lever carries a genuine hypothesis.
- Dynamics check: grad_mean ~1.0-1.8 with GRAD_CLIP 1.0 -> the clip is ACTIVELY biting, so
  GRAD_CLIP 2.0 ~= removing the clip -> gap blowup (exp_2 evidence). Dead.
- Final LR is 1.56e-8 and val is plateaued -> DIV_FACTOR/FINAL_DIV_FACTOR are null.
- The ONLY untested mechanism is the shrink direction (mirror of exp_14: fewer params -> faster
  convergence). It is NOT worth firing: exp_8 already proved fitting-up does NOT raise val (val is
  architecture-ceiling-limited, not fit-speed-limited), and a ~12% param cut converges too slowly
  to beat a lower capacity ceiling. Expected <= +0.3, under the promotion bar (0.62 single-seed or
  both-seeds-beat-master). Firing it = knob-fishing.
- Every other candidate (loss_fn, weight init, PARTITION_SIZES/STRIDES/SQUEEZE_RATIO) is <= +0.2.
- Master verified intact: 68.56, 3.74M params, code from exp_11, clean git tree.
=> The lab is at its ceiling. The correct action is to STOP. If a future session still insists on
   one run, the least-bad is loss_fn-as-fitting-aid (~10%, needs a genuine fitting aid, not found).

## State (round 12)
- master 68.56 (exp_11: LR 1.75e-3 + GRAD_CLIP 1.0 + PCT_START 0.3), gap 12.08, code 9916ca44817c.
  Promoted round 9 via both-seeds-beat-master (68.56/68.77 vs 68.49, mean Δgap +0.47).
- exp_12 (random erasing) KILLED ep27, REFUTED — model is info-hungry; erasing underfits.
- exp_13 (BN_MOMENTUM 0.005) KILLED ep27, REFUTED — staler running stats hurt mid-training eval;
  BN momentum optimum is ~0.01.
- exp_14 (BLOCK_CHANNELS →[64,128,160,160], conv capacity) KILLED ep24, REFUTED — 4.70M params but
  train_loss HIGHER + underfit: the larger model is UNDERTRAINED with the fixed 40-ep schedule.
- Record: 9 losses (exp_6,7,8,9,10,12,13,14 + killed 3,4) vs 1 win (exp_11). H1-H11 all closed.

## FINAL DIAGNOSIS — the model is at its ceiling (optimization/schedule-limited)
- Master val PLATEAUS at ~68.5 over the last 6 ep; train_clean creeps 80.0→80.7; gap 12.2 grows
  slowly. The model is OPTIMIZATION/SCHEDULE-LIMITED — NOT overfit-limited (train_clean only ~80)
  and NOT capacity-limited. Three independent probes converge:
  * exp_12 removing info (erasing) → underfit (info-hungry).
  * exp_8 adding attention capacity → gap +1.42, val flat (capacity→gap).
  * exp_14 adding conv capacity → train_loss higher + underfit (larger model undertrained with the
    fixed schedule; the 3.74M model is well-matched to 40 ep).
- All optimisation knobs at sweet spots (LR 1.75e-3, PCT_START 0.3, GRAD_CLIP 1.0, betas, clip,
  BN_MOMENTUM 0.01); all strong regularisers FROZEN; EMA/SWA + BN-recalibration impossible
  (train.py frozen). Gap rule (Δgap ≤ +0.5) is binding: exp_2 hit 68.70 but gap +1.69 (forbidden).

## Recommendation: CONSOLIDATE — every lever is now tested or exhausted
There is NO remaining lever with a genuine hypothesis. Firing more would be knob-fishing the lab
warns against. The master is protected by the promotion rule, but nothing motivated is left to run.
- IF a future session insists on one more shot, all are ≤~5-10% and lack a hypothesis:
  1. loss_fn in engine.py (~10%): needs a FITTING aid, not a regulariser (model is fit-limited).
  2. weight init (model.py _init_weights std=0.02, ~5%): no hypothesis.
  3. DIV_FACTOR/FINAL_DIV_FACTOR (~5%): final LR already ~1e-8, val plateaus → likely null.
  4. PARTITION_SIZES/STRIDES/SQUEEZE_RATIO (~5%, CRASH risk): capacity direction already closed.
- Do NOT retry: augmentation/occlusion (exp_12), BN_MOMENTUM (exp_9 0.1 & exp_13 0.005 worse; 0.01
  optimal), conv capacity BLOCK_CHANNELS (exp_14), attention capacity HEAD_DIM (exp_8), LR past
  1.75e-3, PCT_START, ATTN_SCALE, betas, input norm, GRAD_CLIP. All at sweet spots or refuted.

## Operational reminders
- Launch confirms DETACHED: `setsid nohup lab confirm N ... > /tmp/runN.log 2>&1 < /dev/null &`
- `lab confirm` rmtree's the run dir on launch (fresh start).
- gpus_free auto-swaps llama-server out during training and back after.
- Probe floor ±1.56 > expected effects → go straight to full confirm (12.2 min), not probe.
- Update facts.md / memory.md / NEXT.md before the round ends.