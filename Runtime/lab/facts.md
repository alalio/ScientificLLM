# facts.md — lab state (HARD LIMIT 150 lines; rewrite and compress, never append history)

## Setup / master
- Master code `539fc780b93b`; CIFAR-100, 300 train and 100 val images/class, 32x32, no Normalize.
- BATCH_SIZE=512 (~59 steps/epoch), EPOCHS=40; OneCycle pct_start=0.3, div_factor=25, final_div=5000, peak LR=1e-3.
- AdamW wd=0.1; BN/LN gains decayed; biases and relative-position tables exempt.
- Soft-target CE with timm Mixup/CutMix (alpha 0.8/1.0, switch 0.5, smoothing 0.1).
- MaxViT-style model; STOCHASTIC_DEPTH=0.2; MBConv BN momentum=0.01; classifier-head BN1d uses PyTorch default momentum=0.1; per-GPU BN (sync_bn=false).

## Master measurements (code `539fc780b93b`, master config)
- final_val_acc=66.9, best=66.9 @ep40, test_acc=66.55; clean train=78.2; train-val gap=11.31 pts (last 3 ep).
- Validation slope last 5 ep=0.11 pts/epoch and still climbing; AMP skipped steps=0; final LR≈8.94e-9.
- errors.json: top1=66.86, top3=85.44, top5=90.78, top10=95.7; NCM=65.12 vs head=66.86; val ceiling estimate=100.0.
- curves.json steps axis: rising at ep40; diagnostic fit val_at_4x_budget=96.09, budget@90=120.4; data axis asymptote=79.905.
- frontier.json: 9 cells; peak a0.5_w0.1_s0 val=57.99, train_clean=65.35 at branch20+5; master cell val=56.63, clean=63.69. H-variance is a hint, not a promotion.
- master_run.json norms: head BN momentum=0.1, running-var median=0.5055, gamma_mean=1.1996; MBConv BN momentum=0.01.
- Round 9 per-class analysis (master final checkpoint): val acc=66.86, ECE=0.1757, mean conf=0.493; class-gap mean=11.36 pts, std=8.71, correlation with val acc=-0.531; head row-norm mean=0.7104, CV=0.0486, row-norm/class-accuracy correlation=0.745. Worst classes include otter/bear/seal and other visually similar classes.

## Belief registry status
- B2 ESTABLISHED (posterior 0.9529): additional step budget can reach 90 under the master recipe; measured on `harness ? / master 539fc780b93b`, master 40-epoch recipe/final_div=5000, diagnostic curves.json.
- B3 ESTABLISHED (posterior 0.9529): more training data alone cannot reach 90 under the master recipe; measured on `harness ? / master 539fc780b93b`, diagnostic data fractions 0.25/0.5/1.0.
- B1 inconclusive (posterior 0.36): val_ceiling_estimate=100 did not support a sub-90 ceiling; not a fact.
- B7 ESTABLISHED (posterior 0.992): lower peak LR 5e-4 improved the branch20+5 paired probe; measured on `harness ? / master 539fc780b93b`, exp_4, seeds 0/1 deltas 2.91/3.17. Branch result only.
- B8 ESTABLISHED (posterior 0.992): late-only 0.5 LR scaling after ep20 improved the branch20+5 paired probe; measured on `harness ? / master 539fc780b93b`, exp_5, seeds 0/1 deltas 2.81/3.15. Branch result only.
- B4/B5/B6/B9/B10/B11/B12/B13 are inconclusive; none supports a promoted mechanism. B12 seed deltas 0.18/0.56; B13 seed deltas +0.22/-1.51.
- B14 is OPEN with no result: exp_11 crashed before metrics, so no belief test was recorded.

## Experiments
- exp_1 / H5 / B4: MBConv BN_MOMENTUM 0.01 -> 0.1. Probe `1229-153843`, branch20+5, seeds 0,1: mean Δval=+1.11 (floor/sqrt2=0.95), Δgap=+0.01; seed deltas +1.69/+0.54. Full confirm seed0: final=66.7 vs master 66.9 (Δ=-0.2), gap=11.15 (Δgap=-0.15). H5 refuted at full-run level; no promotion.
- exp_2 / H6 / B5: FINAL_DIV_FACTOR 5000 -> 100. Probe `1229-164520`, branch20+5: mean Δval=+0.46 within floor ±0.95, Δgap=-0.02; per-seed deltas +0.78/+0.14. H6 inconclusive; no full confirm.
- exp_3 / H7 / B6: ATTN_SCALE_BY_HEAD_DIM True -> False. Probe `1229-173126`, branch20+5: mean Δval=+0.27 within floor ±0.95, Δgap=+0.08; per-seed deltas +0.82/-0.29. H7 inconclusive; no full confirm.
- exp_4 / H8 / B7: BASE_LEARNING_RATE 1e-3 -> 5e-4. Probe `1229-213024`, branch20+5: mean Δval=+3.04 (seeds +2.91/+3.17), Δgap=+0.11; B7 established at branch level. Full runs were killed incomplete: seed0 at ep20 final=48.15; seed1 at ep25 final=54.87. H8 refuted at full-run level; no promotion.
- exp_5 / H9 / B8: late-only 0.5 LR scaling after ep20. Probe `1229-232730`, branch20+5: mean Δval=+2.98 (seeds +2.81/+3.15), Δgap=+0.14; B8 established at branch level. Full seed0 was killed incomplete at ep36, final=65.05, gap=9.5; no promotion.
- exp_6 / H10 / B9: delayed 0.5 LR scaling from ep30. Probe `1230-133924`, branch30+5: mean Δval=+0.21 within floor ±0.95, Δgap=-0.18; per-seed deltas +0.333/+0.09. B9 inconclusive; no full confirm.
- exp_7 / H11 / B10: late-only 0.8 LR scaling after ep20. Probe `1230-143530`, branch20+5: mean Δval=+1.06 (seeds +1.11/+1.00), Δgap=+0.32; multi-seed mean exceeds floor/sqrt2=0.95, but both seeds fail B10's one-seed threshold 1.34. Full seed0: final=66.51 vs master 66.9 (Δ=-0.39), gap=10.74 (Δgap=-0.56), test=65.97. H11 inconclusive; no promotion.
- exp_8 / H12 / B11: transient 0.8 LR scale only during epochs 21-23, then master LR from epoch 24. Probe `1230-155006`, branch20+5: mean Δval=+0.45 (seeds +0.51/+0.39), Δgap=+0.01, within floor ±0.95. B11 inconclusive; no full confirm and no promotion.
- exp_9 / H13 / B12: windowed 0.8 LR scale during epochs 21-30, then master LR after epoch 30. Probe `1230-164016`, branch20+10: mean Δval=+0.37 (seeds +0.18/+0.56), Δgap=-0.08, within floor ±0.95. B12 inconclusive after both seeds failed threshold 1.34; no full confirm and no promotion.
- exp_10 / H14 / B13: classifier-head BatchNorm1d momentum 0.1 -> 0.01 only. Smoke val_acc=4.32 (pass). Probe `1230-174424`, branch20+5, seeds 0,1: mean Δval=-0.65 (seeds +0.22/-1.51), Δgap=-0.14, within floor ±0.95; both B13 seeds failed threshold 1.34. H14 inconclusive; no full confirm and no promotion.
- exp_11 / H15 / B14: final MaxViT stage width 128 -> 256 only. Smoke val_acc=4.19 (pass). Probe `1230-183623` crashed in both seeds: architecture mismatch with master ckpt_ep20.pt; the harness requires `--from 0` for architecture changes. No Δ, no B14 result, no full confirm; H15 inconclusive and B14 open. No promotion.

## Current bottleneck
- Master remains unchanged at 66.9%. The late curve is still rising and the train-val gap is 11.31 pts.
- Global/permanent/windowed late LR reductions and the head-BN momentum reduction have not produced a promotable full-run improvement; do not repeat those probes.
- exp_10 branch analyses do not support another head-only intervention: head running-var median≈1.00 at momentum 0.01 versus master 0.5055 at 0.1; row-norm/class-accuracy correlation remains 0.739/0.687. These are branch checkpoints, not full-run improvements.

## Next experiments (ranked; top = next run)
1. Next round: do not retry exp_11 from ep20. If pursuing width capacity, register a new from-scratch H16/B15 pair and use `--from 0` with an appropriate noise measurement; otherwise choose a branch-compatible intervention only after a fresh measurement. Do not reuse B14 for a different branch.
2. A frontier winner requires operator unfreezing plus the normal probe -> confirm -> promote path. Do not probe frozen frontier knobs through `--set`.
