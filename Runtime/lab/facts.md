# facts.md — lab state (HARD LIMIT 150 lines)

## Current best
- master: final_val_acc 66.95, mean5=66.71, train_clean 77.90, gap 11.19, ECE 0.171
- exp_1 (normalization): mean5=66.65 → Δ=-0.06 (REFUTED H1)
- exp_2 (LR 2e-3): mean5=68.42, final_val 68.70, train_clean 81.34, gap 12.64
  - Δval=+1.75, Δgap=+1.69 → FAILS promotion (Δgap must be ≤+0.5)
  - H2 (LR too low): CONFIRMED — higher LR gives +1.71 val, but overfits badly

## Active runs
- exp_3 seed 0: LR 2e-3 + PCT_START=0.5, LAUNCHED this episode.
  - Peak LR at ep 20 (was ep 12), 20 epochs at high LR instead of 28.
  - Prediction: Δval +1.0 to +1.7, Δgap ≤+0.5.

## Bottleneck hypothesis
**H1 (normalization): REFUTED** — exp_1 neutral.
**H2 (LR too low): CONFIRMED** — exp_2 shows +1.71 val gain with 2e-3.
**New problem: OVERFITTING at high LR.** Gap widened from 10.95 to 12.64 (+1.69).
  Fix: longer warmup (PCT_START=0.5) to reduce time spent at high LR.

## Next experiments (ranked)
1. exp_3 (RUNNING): LR 2e-3 + PCT_START=0.5.
2. If exp_3 gap still too large: try PCT_START=0.6 or PCT_START=0.7.
3. Alternative: combine with weight decay increase (frozen) — not possible.
4. Alternative: DIV_FACTOR=50 (slower initial rise, peak at same time).
5. Architecture: BLOCK_CHANNELS expansion for capacity (may reduce gap at same LR).

## Verified facts
- 2 GPU DDP, ~22s/epoch, ~18 min/run.
- Promotion rule: mean Δval > 0 AND Δgap ≤ +0.5. Threshold 0.62 (2×seed Δ 0.31).
- noise.json: probe floor ±1.56 pts; full-run seed Δ 0.31.
- Master OneCycle: peak 1e-3, PCT_START=0.3 (peak ~ep12), cosine decay to 0.
- exp_2 OneCycle: peak 2e-3, PCT_START=0.3.
- exp_3 OneCycle: peak 2e-3, PCT_START=0.5 (peak ~ep20).
- FROZEN: WEIGHT_DECAY=0.1, STOCHASTIC_DEPTH=0.2, MLP_DROPOUT=0, ATTN_DROPOUT=0.
- NOT FROZEN: BASE_LEARNING_RATE, PCT_START, DIV_FACTOR, FINAL_DIV_FACTOR, GRAD_CLIP,
  BLOCK_CHANNELS, STEM_CHANNELS, BLOCK_LAYERS, SQUEEZE_RATIO, EXPANSION_RATIO,
  MLP_RATIO, BN_MOMENTUM, ATTN_SCALE_BY_HEAD_DIM.

## Gotchas
- Do NOT judge before epoch 35 (runs cross over late).
- exp_2 proves LR works but gap is the blocker; need to attack overfitting.
- Frozen params can't fix overfitting directly (WD=0.1, SD=0.2 fixed).
- PCT_START is the main overfitting lever available (schedule shape).
- metrics.json val_acc is percent (e.g., 68.7 = 68.7%).
