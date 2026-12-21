# facts.md — lab state (HARD LIMIT 150 lines)

## Current best
- master: final_val_acc 66.95 (ep40), train_clean 77.90, gap 11.19 pts (last 3 ep), ECE 0.171, mean_conf 0.499
- exp_1 seed 0: LAUNCHED (pid 9310), started ~now.

## Bottleneck hypothesis
**H1: No input normalization** — CONFIRMED by code inspection.
- to_input() was x/255 only; no per-channel mean/std.
- Now fixed in exp_1: augment() works in [0,1], normalizes at end; to_input() normalizes directly.
- NORM_MEAN=[0.5155,0.4607,0.4541], NORM_STD=[0.2787,0.2519,0.2642] (computed on 5k samples).
- Expected gain: +2 to +4 pts.

## Next experiments (ranked)
1. exp_1 seed 0: running now (~22 min). Judge at ep 35+.
2. If exp_1 > 67.6 (clear 1.5 pt threshold): promote with 1 seed. If 0.62–1.5 pts: run seed 1.
3. If exp_1 wins: next try LR 2e-3, or stochastic depth tweaks, or mixup alpha increase.
4. Second master seed (if time permits) for seed-spread calibration.

## Verified facts
- 2 GPU DDP, ~32 s/epoch, ~22 min/run.
- Promotion rule: mean Δval > 0 and Δgap ≤ +0.5. Full-run seed Δ = 0.31; threshold 0.62.
- noise.json: probe floor ±1.56 pts; full-run seed Δ 0.31.
- Checkpoints: torch.load(p, map_location="cpu", weights_only=False); keys start "model0.".
- metrics.json val_acc is a fraction (0.68), not percentage.
- train_loss on mixed batches not comparable; compare val_loss.
- to_input() used for eval AND clean-train eval; augment() must end in same space as to_input().
- Color jitter clamped to [0,1]; must be in [0,1] space before normalization.

## Gotchas
- exp_1 data.py: augment does x.float().div_(255) (NOT to_input), works in [0,1], calls _normalize at end.
- to_input calls _normalize(x.float().div_(255)) directly.
- NORM constants added to config.py lines 4-5 (not frozen).
