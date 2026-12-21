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

## Untested non-frozen knobs (candidate pool)
- HEAD_DIM 32→16: param-neutral (to_qkv/merge are feat_dim-sized regardless), doubles
  head count AND warms scale to 0.25. Motivated by exp_7 (attention matters). Gap-safe-ish.
- GRAD_CLIP strength (0.5 / 2.0) — 0.5 risks underfit (val rising at ep40)
- BN_MOMENTUM 0.01→0.1 (eval-time BN stats; likely small)
- Capacity: STEM_CHANNELS, BLOCK_CHANNELS, BLOCK_LAYERS, STRIDES, PARTITION_SIZES,
  SQUEEZE_RATIO, EXPANSION_RATIO, MLP_RATIO — gap-risky (model near fit ceiling)
- Schedule: DIV_FACTOR, FINAL_DIV_FACTOR (final LR already ~3e-7; likely null)
- engine.py: AdamW betas (code change, less clean)
- EXHAUSTED: LR magnitude, PCT_START (0.3 optimal), ATTN_SCALE (must stay True), input norm.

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
