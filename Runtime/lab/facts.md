# facts.md — lab state (HARD LIMIT 150 lines)

## Current best
- master: final_val_acc 66.95 (ep40), train_clean 77.90, gap 10.95 pts, ECE 0.171, mean_conf 0.499
- No experiments yet; master has only 1 seed.

## Bottleneck hypothesis
**H1: No input normalization** (data.to_input() = x/255, no per-channel mean/std subtract).
Evidence:
- BN layers receive zero-mean-shifted input; stem BN sees raw [0,1] pixels.
- Standard CIFAR-100 training normalizes by (mean≈0.5, std≈0.25-0.28); this code does not.
- ECE 0.171 at ep40 with mean_conf 0.499 → overconfident; normalization typically improves both acc and calibration.
- Typical gain: +2 to +5 pts on CIFAR with this model size.
Computed stats (5k sample of full train set): mean=[0.5155, 0.4607, 0.4541], std=[0.2787, 0.2519, 0.2642].

## exp_1 (created, NOT yet launched)
- Added NORM_MEAN/NORM_STD to config.py.
- data.py edit PENDING: to_input() must apply (x/255 - mean)/std; augment() must end in same normalized space.
- **Action needed: finish editing exp_1/data.py then launch `lab confirm 1 --seed 0`**.

## Next experiments (ranked)
1. exp_1: input normalization (expect +2-4 pts). NEEDS data.py edit first.
2. After exp_1: consider higher peak LR (1e-3 → 2e-3) or lower BN momentum.
3. Second master seed (for seed-spread reference) if time permits.

## Verified facts
- 2 GPU DDP, ~32 s/epoch, ~22 min/run.
- Promotion rule: mean Δval > 0 and Δgap ≤ +0.5. Full-run seed Δ = 0.31; threshold 0.62.
- Checkpoints: torch.load(p, map_location="cpu", weights_only=False); keys start "model0.".
- metrics.json val_acc is a fraction (0.68), not percentage.
- train_loss on mixed batches not comparable; compare val_loss.
- No experiments in ledger yet.

## Gotchas
- to_input() is used for both eval AND clean-train eval (line 368-369 train.py). augment() calls to_input() at its start (line 25 data.py). So if I normalize in to_input(), augment() will also start from normalized space — need to handle carefully: keep augment in [0,1] then normalize at end, OR normalize in to_input and have augment un-normalize. Cleanest: make to_input normalize, and have augment do its work in [0,1] then call a _normalize at end.
- Color jitter is clamped to [0,1]; if applied after normalization it breaks. Keep jitter in [0,1] then normalize.
