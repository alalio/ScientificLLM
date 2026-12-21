# facts.md — lab state (HARD LIMIT 150 lines)

## Current best
- master: final_val_acc 66.95, mean5=66.71, train_clean 77.90, gap 11.19, ECE 0.171
- exp_1 (normalization): mean5=66.65, test=67.30 → Δ=-0.06 vs baseline (NEUTRAL, not promotable)

## Active runs
- exp_2 seed 0: LR 2e-3, launched this episode, ~22 min expected. Prediction +1 to +3 pts.

## Bottleneck hypothesis
**H1 (normalization): REFUTED** — exp_1 mean5=66.65 vs baseline 66.71, within seed noise.
**H2 (undertraining / LR too low): OPEN** — val curve still rising at ep40 (66.59→66.87→66.95);
  peak LR 1e-3 may be too conservative for a 3.7M-param ViT. Raising to 2e-3 should reach a better min.

## Next experiments (ranked)
1. exp_2 seed 0: LR 2e-3 — RUNNING NOW.
2. If exp_2 < 0.62 pts: try PCT_START=0.4 (longer warmup) or LR=3e-3.
3. After LR established: try STOCHASTIC_DEPTH 0.3 or BLOCK_CHANNELS [64,128,192,192].

## Verified facts
- 2 GPU DDP, ~22s/epoch, ~22 min/run.
- Promotion rule: mean Δval > 0 AND Δgap ≤ +0.5. Full-run seed Δ = 0.31; threshold 0.62.
- noise.json: probe floor ±1.56 pts; full-run seed Δ 0.31.
- Checkpoints: torch.load(p, map_location="cpu", weights_only=False); keys start "model0.".
- metrics.json val_acc is a fraction (0.68), not percentage.
- train_loss on mixed batches not comparable; compare val_loss.

## Gotchas
- exp_1 data.py: augment works in [0,1], normalizes at end; to_input normalizes directly.
- NORM constants in exp_1/config.py lines 4-5 (not frozen, but irrelevant now).
- exp_2 is a clean 1-line change: BASE_LEARNING_RATE 1e-3 → 2e-3. Smoke test passed.
