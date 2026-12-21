# Next action

## State (round 10)
- master 68.56 (exp_11: LR 1.75e-3 + GRAD_CLIP 1.0 + PCT_START 0.3), gap 12.08, code 9916ca44817c.
  Promoted round 9 via both-seeds-beat-master (68.56/68.77 vs 68.49, mean Δgap +0.47).
- exp_12 (random erasing / CutOut in data.py) KILLED ep27: val 60.6 vs 68.56, gap 6.98. REFUTED.
  H9 refuted. Erasing removed information the model could not afford -> train_clean AND val fell
  together (UNDERFIT). 7 losses (exp_6,7,8,9,10,12 + killed 3,4) vs 1 win (exp_11).

## REVISED DIAGNOSIS — the model is at its ceiling
- Master val PLATEAUS at ~68.5 over the last 6 ep (68.14->68.56); train_clean creeps 80.0->80.7;
  gap 12.2 grows slowly. The model is INFORMATION/FIT-LIMITED, not overfit-limited (train_clean
  only ~80, never memorises).
- exp_12: removing information (erasing) -> underfit. exp_8: adding capacity -> gap +1.42, val flat.
  BOTH directions closed. The earlier "overfit-limited, needs generalisation" framing was WRONG.
- All optimisation knobs at sweet spots (LR 1.75e-3, PCT_START 0.3, GRAD_CLIP 1.0, betas, clip);
  all strong regularisers FROZEN (WD, mixup, cutmix, LS, dropouts, SD); EMA/SWA impossible
  (train.py frozen). Gap rule (Δgap ≤ +0.5) is binding: exp_2 hit 68.70 but gap +1.69 (forbidden).

## Recommendation: CONSOLIDATE — do NOT fire more single-knob shots
The model is at its val ceiling (~68.5-68.6) for this architecture + data + schedule. Remaining
levers are all low-odds and speculative; firing them is knob-fishing the lab warns against.
- IF a future session insists on one more shot, ranked by odds (all ≤~10%, master is protected by
  the promotion rule so a loss cannot hurt it):
  1. loss_fn in engine.py (~10%): needs a FITTING aid, not a regulariser (model is fit-limited).
  2. architecture shape (~10%, CRASH risk): BLOCK_CHANNELS/LAYERS/STEM/ratios — but exp_8 showed
     capacity->gap, and partition/stride changes must divide feature-map dims. Low confidence.
  3. BN_MOMENTUM 0.005 (~5%): exp_9 showed smoother(0.01)>fresher(0.1); 0.005 is a coin-flip
     extrapolation. Eval-time-only lever (cannot cause over/underfit).
  4. DIV_FACTOR/FINAL_DIV_FACTOR (~5%): final LR already ~1e-8, val plateaus -> likely null.
- Do NOT retry: augmentation/occlusion (exp_12), LR past 1.75e-3, PCT_START, ATTN_SCALE, HEAD_DIM,
  betas, input norm, GRAD_CLIP. All at sweet spots or refuted.

## Operational reminders
- Launch confirms DETACHED: `setsid nohup lab confirm N ... > /tmp/runN.log 2>&1 < /dev/null &`
- `lab confirm` rmtree's the run dir on launch (fresh start).
- gpus_free auto-swaps llama-server out during training and back after.
- Probe floor ±1.56 > expected effects -> go straight to full confirm (12.2 min), not probe.
- Update facts.md / memory.md / NEXT.md before the round ends.