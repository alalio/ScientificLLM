# Next action

## State (round 11)
- master 68.56 (exp_11: LR 1.75e-3 + GRAD_CLIP 1.0 + PCT_START 0.3), gap 12.08, code 9916ca44817c.
  Promoted round 9 via both-seeds-beat-master (68.56/68.77 vs 68.49, mean Δgap +0.47).
- exp_12 (random erasing) KILLED ep27, REFUTED — model is info/fit-limited, erasing underfits.
- exp_13 (BN_MOMENTUM 0.005) KILLED ep27, REFUTED — weight trajectory identical to master (train_loss
  matched) but staler running stats hurt mid-training eval. BN momentum optimum is ~0.01.
- Record: 8 losses (exp_6,7,8,9,10,12,13 + killed 3,4) vs 1 win (exp_11). H1-H10 all closed.

## REVISED DIAGNOSIS — the model is at its ceiling
- Master val PLATEAUS at ~68.5 over the last 6 ep (68.14→68.56); train_clean creeps 80.0→80.7;
  gap 12.2 grows slowly. The model is INFORMATION/FIT-LIMITED, not overfit-limited (train_clean
  only ~80, never memorises).
- exp_12: removing information (erasing) → underfit. exp_8: adding capacity → gap +1.42, val flat.
  exp_13: BN momentum is eval-time-only and 0.01 is the optimum. BOTH directions closed.
- All optimisation knobs at sweet spots (LR 1.75e-3, PCT_START 0.3, GRAD_CLIP 1.0, betas, clip,
  BN_MOMENTUM 0.01); all strong regularisers FROZEN (WD, mixup, cutmix, LS, dropouts, SD);
  EMA/SWA + BN-recalibration impossible (train.py frozen). Gap rule (Δgap ≤ +0.5) is binding:
  exp_2 hit 68.70 but gap +1.69 (forbidden).

## Recommendation: CONSOLIDATE — do NOT fire more single-knob shots
The model is at its val ceiling (~68.5-68.6) for this architecture + data + schedule. Every
remaining lever is ≤~10% odds and lacks a genuine hypothesis; firing them is knob-fishing the lab
warns against. The master is protected by the promotion rule, but there is no motivated experiment
left to run.
- IF a future session insists on one more shot, ranked by odds (all speculative):
  1. loss_fn in engine.py (~10%): needs a FITTING aid, not a regulariser (model is fit-limited).
  2. architecture shape (~10%, CRASH risk): BLOCK_CHANNELS/LAYERS/STEM/ratios — but exp_8 showed
     capacity→gap, and partition/stride changes must divide feature-map dims. Low confidence.
  3. weight init (model.py _init_weights std=0.02, ~5%): no strong hypothesis.
  4. DIV_FACTOR/FINAL_DIV_FACTOR (~5%): final LR already ~1e-8, val plateaus → likely null.
- Do NOT retry: augmentation/occlusion (exp_12), BN_MOMENTUM (exp_9 0.1 & exp_13 0.005 both worse;
  0.01 optimal), LR past 1.75e-3, PCT_START, ATTN_SCALE, HEAD_DIM, betas, input norm, GRAD_CLIP.

## Operational reminders
- Launch confirms DETACHED: `setsid nohup lab confirm N ... > /tmp/runN.log 2>&1 < /dev/null &`
- `lab confirm` rmtree's the run dir on launch (fresh start).
- gpus_free auto-swaps llama-server out during training and back after.
- Probe floor ±1.56 > expected effects → go straight to full confirm (12.2 min), not probe.
- Update facts.md / memory.md / NEXT.md before the round ends.