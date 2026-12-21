# facts.md — lab state (HARD LIMIT 150 lines)

## Current best
- master: final_val_acc 68.56, best 68.63 @ep39, gap 12.08, code 9916ca44817c
  (= exp_11: LR 1.75e-3, PCT_START 0.3, GRAD_CLIP 1.0; promoted round 9, gain +0.17 over 2 seeds
   [68.56, 68.77 vs 68.49], Δgap +0.47 — both-seeds-beat-master path, H8 confirmed)
- Old master exp_5 (LR 1.5e-3 + clip): 68.49, gap 11.60 — archived history/1221-211230
- Older master (LR 1e-3, no clip): 66.95, gap 11.19 — archived history/1221-181743

## Active runs
- exp_14 (BLOCK_CHANNELS [64,128,128,128]→[64,128,160,160], conv capacity) — confirm seed 0
  launching round 11. LAST untested lever (could raise the fit-limited ceiling). H11, predicted
  "+0.2". Smoke PASS. See NEXT.md for the decision tree.

## Dead / refuted
- exp_1 (input normalization): neutral (Δ-0.06). REFUTED.
- exp_3 (LR 2e-3 + PCT_START 0.5): killed at ep20 twice. DROPPED.
- exp_4 (LR 2e-3 + PCT_START 0.6): killed at ep20. DROPPED.
- exp_6 (PCT_START 0.2): Δval -1.0, Δgap +0.63. REFUTED. Earlier peak (ep8) hurts:
  less time learning at moderate LR outweighs extra annealing. H3 direction WRONG.
- exp_7 (ATTN_SCALE_BY_HEAD_DIM False): KILLED ep25, val 58.1, 1-3 pts below master from ep19.
  REFUTED. Cooler attention (scale 0.088 vs 0.177) → near-uniform softmax → severe UNDERFIT.
  Model NEEDS sharp/standard attention. Keep ATTN_SCALE_BY_HEAD_DIM=True.
- exp_8 (HEAD_DIM 32→16): Δval -0.1, Δgap +1.42. REFUTED. 2x heads + warmer scale (0.25),
  param-neutral, but extra expressiveness → FITTING (train_clean +1.3), val flat. Model is
  OVERFIT-LIMITED. HEAD_DIM 32 + ATTN_SCALE True is the sweet spot; don't add attn capacity.
- exp_9 (BN_MOMENTUM 0.01→0.1): Δval -0.41, Δgap +0.74. REFUTED. Noisier eval-time running
  stats hurt; 0.01 (smoother) is better. BN stats alone move val ~0.4 pts but recalibration
  is in frozen train.py. Keep BN_MOMENTUM=0.01.
- exp_10 (AdamW betas 0.999→0.95): Δval -0.62, Δgap +0.57. REFUTED. Noisier 2nd-moment →
  aggressive fitting → overfit. Keep betas (0.9, 0.999). Optimisation FULLY exhausted.
- exp_12 (random erasing / CutOut, prob 0.5, 8-14px box in data.augment): KILLED ep27 (epochs
  25-27 ran -3.7/-3.6/-2.0 vs master), val 60.6 vs 68.56, gap 6.98 (master 12.08). REFUTED.
  Erasing removed information the model could not afford: train_clean AND val both fell together
  (small gap) = UNDERFIT, not overfit. H9 direction WRONG. See Key findings: model is
  INFORMATION/FIT-LIMITED, not overfit-limited. Do NOT add occlusion/removal augmentations.
- exp_13 (BN_MOMENTUM 0.01→0.005): KILLED ep27 (epochs 25-27 -2.0/-1.3/-3.3 vs master), val 59.3,
  gap 7.91. REFUTED. train_loss IDENTICAL to master (weight trajectory seed-identical — BN momentum
  IS eval-time-only), but staler running stats (0.005 ~200-step EMA) degrade eval-mode norm while
  weights still move mid-training. BN momentum optimum ~0.01 (0.1 too noisy/exp_9, 0.005 too stale).
  Do NOT change BN_MOMENTUM.

## Key findings (mechanism map)
- LR frontier (val / Δgap): 1.0e-3 → 66.95; 1.5e-3+clip1.0 → 68.49/+0.41; 1.75e-3+clip1.0 →
  68.67/+0.47 (2-seed mean, PROMOTED); 2e-3 no-clip → 68.70/+1.69. Val nearly flat past 1.75e-3
  → LR lever EXHAUSTED. Clip 1.0 holds the gap ≤+0.5 up to 1.75e-3.
- PCT_START: 0.2 → -1.0 (ep6); 0.3 → best; >0.3 at LR 2e-3 → killed at ep20. 0.3 is the sweet spot.
- GRAD_CLIP 1.0 (global-norm clip; typical norm ~1) tames gap growth: no-clip 2e-3 gap +1.69 →
  clip 1.0 1.5e-3 gap +0.41. Mild clip trims only spikes.
- REVISED DIAGNOSIS (round 10, after exp_12): master val PLATEAUS at ~68.5 over the last 6 ep
  (68.14→68.56), train_clean creeps 80.0→80.7, gap 12.2 grows slowly. Model is INFORMATION/
  FIT-LIMITED at its val ceiling — NOT overfit-limited (train_clean only ~80, never memorises).
  exp_12 proved it: removing information (erasing) dropped train_clean AND val together (underfit).
  So the earlier "needs generalisation, not more fitting" framing was WRONG. The model cannot fit
  more from this data/arch; it is at the ceiling. Removing info hurts; adding capacity (exp_8)
  only widens the gap. Both directions closed.
- EMA/SWA IMPOSSIBLE: train.py (loop + eval) is frozen; engine.py has no hook.
- All strong regularisers FROZEN (WD, mixup, cutmix, LS, dropouts, SD).
- Attention sharpness is a STRONG lever (exp_7): halving the scale → underfit + kill.
  Model is attention-sensitive → explore attention CAPACITY (head count), not weakening.

## Untested non-frozen knobs (candidate pool, ranked)
- NEW AUGMENTATION (random erasing): TESTED (exp_12, REFUTED — underfit, model is info-limited).
  Do NOT retry occlusion/removal augmentation. LR 1.75e-3 (exp_11): DONE, PROMOTED.
- Loss function (engine.py loss_fn): model is fit-limited; extra loss regularisation risks more
  underfit. A FITTING aid (not a regulariser) would be needed. Speculative, ~10%.
- Architecture shape (PARTITION_SIZES, STRIDES, SQUEEZE_RATIO, BLOCK_CHANNELS): the only lever that
  could raise the fit ceiling, but uncertain + crash risk (partition sizes must divide feature-map
  dims) + exp_8 showed capacity→gap not val. ~10%.
- Schedule DIV_FACTOR/FINAL_DIV_FACTOR: final LR already ~1e-8; val plateaus → likely null. ~5%.
- BN_MOMENTUM 0.005: TESTED (exp_13, REFUTED — staler running stats hurt mid-training eval;
  optimum is ~0.01). Weight init (model.py _init_weights std=0.02): speculative, ~5%.
- EXHAUSTED (all at sweet spots, do NOT retry): LR 1.75e-3, PCT_START 0.3, ATTN_SCALE True,
  HEAD_DIM 32, GRAD_CLIP 1.0, BN_MOMENTUM 0.01, betas (0.9,0.999), input norm, augmentation.
- Model is INFORMATION/FIT-LIMITED at ~68.5-68.6 (val plateau). 8 losses (exp_6,7,8,9,10,12,13 +
  killed 3,4) vs 1 win (exp_11). Strongly suggests CONSOLIDATE: document the ceiling; do NOT fire
  single-knob shots. No remaining lever has a genuine hypothesis (all ≤~10%, speculative).

## Verified facts
- 2 GPU DDP, ~22s/epoch, full run ~12.2 min (faster than the old 22 min estimate).
- Promotion rule: mean Δval > 0 AND Δ > 0.62 (single seed) AND Δgap ≤ +0.5.
- noise.json: probe floor ±1.56 pts; full-run seed Δ 0.31.
- KILL_FROM_EPOCH=20, KILL_PATIENCE=3, KILL_MARGIN=1.0 (vs master curve).
- Probe underpowered for expected effects < 1.56 → go straight to full confirm.
- FROZEN: WEIGHT_DECAY=0.1, STOCHASTIC_DEPTH=0.2, MLP_DROPOUT=0, ATTN_DROPOUT=0,
  MIXUP_*, CUTMIX_ALPHA, LABEL_SMOOTHING=0.1, JITTER, BATCH_SIZE, EPOCHS, data keys.
- NOT FROZEN: BASE_LEARNING_RATE, PCT_START, DIV_FACTOR, FINAL_DIV_FACTOR, GRAD_CLIP,
  BLOCK_CHANNELS, STEM_CHANNELS, BLOCK_LAYERS, SQUEEZE_RATIO, EXPANSION_RATIO,
  MLP_RATIO, BN_MOMENTUM, ATTN_SCALE_BY_HEAD_DIM, HEAD_DIM, STRIDES, PARTITION_SIZES.
- metrics.json val_acc is percent. final_val_acc = last-epoch val (decision metric).

## Gotchas
- Do NOT judge before epoch 35 (runs cross over late).
- PCT_START > 0.3 with LR 2e-3 → KILLED at ep20; PCT_START 0.2 → -1.0. Leave at 0.3.
- Do NOT lower LR peak past 1.5e-3 (frontier flat, gap grows).
- `lab confirm` rmtree's the run dir on launch (fresh start; no resume).
- Launch confirms detached: `setsid nohup lab confirm N ... > /tmp/runN.log 2>&1 < /dev/null &`
  so the job + ledger write survive a round kill (kill_tree hits my process group;
  training itself is start_new_session'd but the confirm wrapper would die).
- gpus_free swaps llama-server out during training and back after — automatic, safe.
- exp_1..4 remain "UNPROBED" in status; they are stale vs the new master. Ignore/reuse dirs.
