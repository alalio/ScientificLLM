# facts.md — lab state (HARD LIMIT 150 lines)

## Current best
- master: final_val_acc 66.95, mean5=66.71, train_clean 77.90, gap 11.19, ECE 0.171
- exp_1 (normalization): mean5=66.65 → Δ=-0.06 (REFUTED H1)
- exp_2 (LR 2e-3): mean5=68.42, final_val 68.70, train_clean 81.34, gap 12.64
  - Δval=+1.75, Δgap=+1.69 → FAILS promotion (Δgap must be ≤+0.5)
  - H2 (LR too low): CONFIRMED — higher LR gives +1.71 val, but overfits badly

## Active runs
- exp_4 seed 0: LR 2e-3 + PCT_START=0.6 (LAUNCHING NOW)
  - Peak LR at ep 24, only 16 epochs at high LR (vs 28 in exp_2).
  - Prediction: Δval +0.5 to +1.5, Δgap ≤+0.5.

## Dead runs
- exp_3 (killed twice at ep20): harness killed before completion both times. DROPPED.

## Bottleneck hypothesis
**H1 (normalization): REFUTED** — exp_1 neutral.
**H2 (LR too low): CONFIRMED** — exp_2 shows +1.71 val gain with 2e-3.
**New problem: OVERFITTING at high LR.** Gap widened from 10.95 to 12.64 (+1.69).
  Fix: longer warmup (PCT_START) to reduce time spent at high LR.
  exp_3 (PCT_START=0.5) was killed; now trying PCT_START=0.6 directly.

## Next experiments (ranked)
1. exp_4 (LAUNCHING): LR 2e-3 + PCT_START=0.6.
2. If exp_4 gap still >+0.5: try PCT_START=0.7 (28 warmup, 12 decay).
3. Alternative: DIV_FACTOR=50 (slower initial rise).
4. Architecture: BLOCK_CHANNELS expansion for capacity.
5. If all PCT_START variants fail: BN_MOMENTUM tuning or SQUEEZE_RATIO.

## Verified facts
- 2 GPU DDP, ~22s/epoch, ~18 min/run.
- Promotion rule: mean Δval > 0 AND Δgap ≤ +0.5. Threshold 0.62 (2×seed Δ 0.31).
- noise.json: probe floor ±1.56 pts; full-run seed Δ 0.31.
- Master OneCycle: peak 1e-3, PCT_START=0.3 (peak ~ep12), cosine decay to 0.
- exp_2 OneCycle: peak 2e-3, PCT_START=0.3.
- exp_4 OneCycle: peak 2e-3, PCT_START=0.6 (peak ~ep24).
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
- exp_3 killed twice → dropped. Don't retry PCT_START=0.5.
- If PCT_START=0.6 also fails gap, try 0.7 or alternative architecture.
