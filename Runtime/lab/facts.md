# facts.md — lab state (HARD LIMIT 150 lines)

## Current best
- master: final_val_acc 68.49, best 68.5 @ep39, gap 11.60, code 91dfa5b2e1d6
  (= exp_5: LR 1.5e-3, PCT_START 0.3, GRAD_CLIP 1.0; promoted round 2, gain +1.54, Δgap +0.41)
- Old master (LR 1e-3, no clip): 66.95, gap 11.19 — archived in history/1221-181743

## Active runs
- NONE (exp_6 finished, failed — see below)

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

## Key findings (mechanism map)
- LR frontier (val / Δgap vs old master): 1.0e-3 → 66.95 / —; 1.5e-3+clip1.0 → 68.49 / +0.41;
  2e-3 no-clip → 68.70 / +1.69. Val nearly flat past 1.5e-3 → LR lever EXHAUSTED.
- PCT_START: 0.2 → -1.0 (ep6); 0.3 → best; >0.3 at LR 2e-3 → killed at ep20. 0.3 is the sweet spot.
- GRAD_CLIP 1.0 (global-norm clip; typical norm ~1) tames gap growth: no-clip 2e-3 gap +1.69 →
  clip 1.0 1.5e-3 gap +0.41. Mild clip trims only spikes.
- Val still rising at ep40 (ep30→40: 64.7→68.5) but train_clean only ~80 → model is NOT
  memorizing hard; it is near its fit-limited val ceiling (~68.7). Further gains need
  generalisation, not more fitting. Gap rule (Δgap ≤ +0.5) enforces this.
- EMA/SWA IMPOSSIBLE: train.py (loop + eval) is frozen; engine.py has no hook.
- All strong regularisers FROZEN (WD, mixup, cutmix, LS, dropouts, SD).
- Attention sharpness is a STRONG lever (exp_7): halving the scale → underfit + kill.
  Model is attention-sensitive → explore attention CAPACITY (head count), not weakening.

## Untested non-frozen knobs (candidate pool, ranked)
- AdamW betas (engine.py, beta2 0.999→0.95): ONLY remaining optimisation lever (where the
  exp_5 win came from). Run is 2320 steps; beta2=0.999 (window ~1000) is still warming up for
  much of it, so the 2nd moment / LR-scaling is slow to form. beta2=0.95 (window ~20) forms
  faster → better convergence possible. GRAD_CLIP 1.0 guards instability. Code change, uncertain.
  CURRENT PICK (exp_10).
- BN_MOMENTUM: TESTED (exp_9, 0.1 worse). 0.005 untested but likely ~optimal/null. AVOID raising.
- GRAD_CLIP: 0.5 likely KILLED (slower convergence → below master ep20-25, like exp_7);
  2.0 → more fitting → gap risk. 1.0 appears optimal. AVOID.
- Capacity/expressiveness (STEM/BLOCK_CHANNELS, EXPANSION/MLP_RATIO, BLOCK_LAYERS):
  DEAD END — exp_8 proved added capacity → fitting/gap, not val (overfit-limited).
- Architecture shape (STRIDES, PARTITION_SIZES, SQUEEZE_RATIO): uncertain, bigger changes,
  partition sizes must divide feature-map dims (crash risk).
- Schedule DIV_FACTOR/FINAL_DIV_FACTOR: final LR already ~3e-7; likely null.
- EXHAUSTED: LR magnitude, PCT_START (0.3), ATTN_SCALE (True), HEAD_DIM (32), input norm,
  GRAD_CLIP (1.0), BN_MOMENTUM (0.01). Model is OVERFIT-LIMITED at ~68.5-68.7 with heavy
  regularisers frozen. 4 straight losses (exp_6..9) after the exp_5 win → near a well-tuned
  optimum. If exp_10 fails, CONSOLIDATE (confirm master seed 1) + document the ceiling.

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
