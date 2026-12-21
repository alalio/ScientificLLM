# facts.md — lab state (HARD LIMIT 150 lines)

## Current best
- master: final_val_acc 66.95, mean5=66.71, train_clean 77.90, gap 11.19, ECE 0.171
- exp_2 (LR 2e-3, PCT_START=0.3): mean5=68.42, final_val 68.70, train_clean 81.34, gap 12.64
  - Δval=+1.75, Δgap=+1.69 → FAILS promotion (Δgap must be ≤+0.5)

## Active runs
- NONE. exp_4 (LR 2e-3 + PCT_START=0.6) was KILLED at ep20. Same pattern as exp_3 (PCT_START=0.5).

## Dead runs
- exp_1 (normalization): neutral, REFUTED.
- exp_3 (PCT_START=0.5): killed at ep20 twice. DROPPED.
- exp_4 (PCT_START=0.6): killed at ep20 once. DROPPED.

## Key finding: PCT_START > 0.3 with LR 2e-3 → KILL at ep20
- exp_3 (0.5) and exp_4 (0.6) both killed at exactly ep20.
- exp_2 (PCT_START=0.3, LR 2e-3) completed fine.
- Likely cause: with PCT_START=0.5/0.6, peak LR at 2e-3 comes later (ep20/24),
  but the rising phase means LR is still high during ep10-20 when model is less stable.
  With PCT_START=0.3, LR is already decaying by ep20, so no kill.
- CONCLUSION: Don't use PCT_START > 0.3 with LR 2e-3. Instead use moderate LR with PCT_START=0.3.

## Next experiments (ranked)
1. exp_5 (READY): LR 1.5e-3, PCT_START=0.3, GRAD_CLIP=1.0.
   - Rationale: moderate LR increase (proven stable at 0.3), grad clip for extra stability.
   - Prediction: Δval +0.5 to +1.0, Δgap ≤+0.5.
2. If exp_5 Δgap still >+0.5: try LR 1.5e-3 + FINAL_DIV_FACTOR=100 (sharper end decay).
3. Alternative: architecture (BLOCK_CHANNELS) for capacity without LR change.

## Verified facts
- 2 GPU DDP, ~22s/epoch, ~18 min/run.
- Promotion rule: mean Δval > 0 AND Δgap ≤ +0.5.
- noise.json: probe floor ±1.56 pts; full-run seed Δ 0.31.
- Master OneCycle: peak 1e-3, PCT_START=0.3 (peak ~ep12), cosine decay to 0.
- exp_2 OneCycle: peak 2e-3, PCT_START=0.3.
- exp_5 OneCycle: peak 1.5e-3, PCT_START=0.3, GRAD_CLIP=1.0.
- FROZEN: WEIGHT_DECAY=0.1, STOCHASTIC_DEPTH=0.2, MLP_DROPOUT=0, ATTN_DROPOUT=0.
- NOT FROZEN: BASE_LEARNING_RATE, PCT_START, DIV_FACTOR, FINAL_DIV_FACTOR, GRAD_CLIP,
  BLOCK_CHANNELS, STEM_CHANNELS, BLOCK_LAYERS, SQUEEZE_RATIO, EXPANSION_RATIO,
  MLP_RATIO, BN_MOMENTUM, ATTN_SCALE_BY_HEAD_DIM.

## Gotchas
- Do NOT judge before epoch 35 (runs cross over late).
- PCT_START > 0.3 with LR 2e-3 gets KILLED at ep20 (exp_3, exp_4). DON'T retry.
- exp_2 proves LR 2e-3 works but gap is the blocker.
- Frozen params can't fix overfitting directly (WD=0.1, SD=0.2 fixed).
- metrics.json val_acc is percent (e.g., 68.7 = 68.7%).
- GRAD_CLIP=1.0 is new in exp_5; not tested before. Should be safe (just clips large grads).
