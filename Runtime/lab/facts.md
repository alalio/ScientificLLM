# facts.md — lab state (HARD LIMIT 150 lines)

## Current best
- master: final_val_acc 66.95, mean5=66.71, train_clean 77.90, gap 11.19, ECE 0.171
- exp_1 (normalization): mean5=66.65 → Δ=-0.06 (NEUTRAL, refuted H1)

## Active runs
- exp_2 seed 0: LR 2e-3, at epoch 29/40 (~5 min left).
  - At ep 29: val_acc 63.7 vs master 63.8 (tied). Higher LR NOT helping at mid-training.
  - LR schedule: peak 2e-3 reached ~ep 14, cosine decay to ~0 by ep 40.
  - Prediction was +1 to +3 pts; current trajectory suggests Δ≈0 (within noise).

## Bottleneck hypothesis
**H1 (normalization): REFUTED** — exp_1 neutral.
**H2 (LR too low / undertraining): WEAKENING** — exp_2 LR 2e-3 is tracking master
  closely by ep 29 (63.7 vs 63.8). If final is within ±0.5, LR is NOT the bottleneck.
  Next suspect: architecture/capacity (stochastic depth, channels) or augmentation strength.

## Next experiments (ranked)
1. Wait for exp_2 seed 0 to finish (~5 min). If Δ < 0.62, H2 refuted, do NOT need seed 1.
2. If H2 refuted: try STOCHASTIC_DEPTH=0.4 (more regularization may reduce gap 11.19).
3. Alternative: BLOCK_CHANNELS [64,96,192,192] for 3.7M→5M params (capacity).
4. Or: PCT_START=0.5 (longer warmup, gentler decay → better min).

## Verified facts
- 2 GPU DDP, ~22s/epoch, ~18 min/run.
- Promotion rule: mean Δval > 0 AND Δgap ≤ +0.5. Threshold 0.62 (2×seed Δ 0.31).
- noise.json: probe floor ±1.56 pts; full-run seed Δ 0.31.
- Checkpoints: torch.load(p, map_location="cpu", weights_only=False); keys start "model0.".
- metrics.json val_acc is integer counts out of 10000 (divide by 100 for %).
- train_loss on mixed batches not comparable; compare val_loss.
- Master OneCycle: peak 1e-3, ~35% warmup (peak ~ep14), cosine decay to 0.
- exp_2 OneCycle: peak 2e-3, same warmup fraction.

## Gotchas
- Do NOT judge before epoch 35 (runs cross over late).
- exp_2 at ep 29 is tied with master → likely refuted, but wait for final mean5.
- master/run/metrics.json curves are per-epoch lists (0-indexed).
