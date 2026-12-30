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
- Cached activation diagnostics: later master attention entropy is about 0.63-0.70 with logit_std about 2.0-2.6 and MLP residual ratios about 0.03-0.08; the exp_12 branch has entropy about 0.50-0.60 and MLP ratios about 0.03-0.05. These motivate a representation hypothesis, not a causal conclusion.

## Belief registry status
- B2 ESTABLISHED (posterior 0.9529): additional step budget can reach 90 under the master recipe; measured on `harness ? / master 539fc780b93b`, master 40-epoch recipe/final_div=5000, diagnostic curves.json.
- B3 ESTABLISHED (posterior 0.9529): more training data alone cannot reach 90 under the master recipe; measured on `harness ? / master 539fc780b93b`, diagnostic data fractions 0.25/0.5/1.0.
- B7 ESTABLISHED (posterior 0.992): lower peak LR 5e-4 improved the branch20+5 paired probe; measured on `harness ? / master 539fc780b93b`, exp_4, seeds 0/1 deltas 2.91/3.17. Branch result only.
- B8 ESTABLISHED (posterior 0.992): late-only 0.5 LR scaling after ep20 improved the branch20+5 paired probe; measured on `harness ? / master 539fc780b93b`, exp_5, seeds 0/1 deltas 2.81/3.15. Branch result only.
- B1/B4/B5/B6/B9/B10/B11/B12/B13/B15/B16/B17 are inconclusive; none supports a promoted mechanism. B15 seed deltas +0.57/-1.39; B16 -2.22/-5.17; B17 +0.94/-0.51. B16 posterior=0.384; B17 posterior=0.429.
- B14 remains OPEN with no result: exp_11 crashed before metrics, so no belief test was recorded. Do not reuse B14 for another branch.

## Experiments
- exp_1 / H5 / B4: MBConv BN_MOMENTUM 0.01 -> 0.1. Probe `1229-153843`, branch20+5, seeds 0,1: mean Δval=+1.11 (old floor/sqrt2=0.95), Δgap=+0.01; seed deltas +1.69/+0.54. Full confirm seed0: final=66.7 vs master 66.9 (Δ=-0.2), gap=11.15 (Δgap=-0.15). H5 refuted at full-run level; no promotion.
- exp_2 / H6 / B5: FINAL_DIV_FACTOR 5000 -> 100. Probe `1229-164520`, branch20+5: mean Δval=+0.46 within old floor ±0.95, Δgap=-0.02; per-seed deltas +0.78/+0.14. H6 inconclusive; no full confirm.
- exp_3 / H7 / B6: ATTN_SCALE_BY_HEAD_DIM True -> False. Probe `1229-173126`, branch20+5: mean Δval=+0.27 within old floor ±0.95, Δgap=+0.08; per-seed deltas +0.82/-0.29. H7 inconclusive; no full confirm.
- exp_4 / H8 / B7: BASE_LEARNING_RATE 1e-3 -> 5e-4. Probe `1229-213024`, branch20+5: mean Δval=+3.04 (seeds +2.91/+3.17), Δgap=+0.11; B7 established at branch level. Full runs were killed incomplete: seed0 at ep20 final=48.15; seed1 at ep25 final=54.87. H8 refuted at full-run level; no promotion.
- exp_5 / H9 / B8: late-only 0.5 LR scaling after ep20. Probe `1229-232730`, branch20+5: mean Δval=+2.98 (seeds +2.81/+3.15), Δgap=+0.14; B8 established at branch level. Full seed0 was killed incomplete at ep36, final=65.05, gap=9.5; no promotion.
- exp_6 / H10 / B9: delayed 0.5 LR scaling from ep30. Probe `1230-133924`, branch30+5: mean Δval=+0.21 within old floor ±0.95, Δgap=-0.18; per-seed deltas +0.333/+0.09. B9 inconclusive; no full confirm.
- exp_7 / H11 / B10: late-only 0.8 LR scaling after ep20. Probe `1230-143530`, branch20+5: mean Δval=+1.06 (seeds +1.11/+1.00), Δgap=+0.32; multi-seed mean exceeds old floor/sqrt2=0.95, but both seeds fail B10's one-seed threshold 1.34. Full seed0: final=66.51 vs master 66.9 (Δ=-0.39), gap=10.74 (Δgap=-0.56), test=65.97. H11 inconclusive; no promotion.
- exp_8 / H12 / B11: transient 0.8 LR scale only during epochs 21-23, then master LR from epoch 24. Probe `1230-155006`, branch20+5: mean Δval=+0.45 (seeds +0.51/+0.39), Δgap=+0.01, within old floor ±0.95. B11 inconclusive; no full confirm and no promotion.
- exp_9 / H13 / B12: windowed 0.8 LR scale during epochs 21-30, then master LR after epoch 30. Probe `1230-164016`, branch20+10: mean Δval=+0.37 (seeds +0.18/+0.56), Δgap=-0.08, within old floor ±0.95. B12 inconclusive after both seeds failed threshold 1.34; no full confirm and no promotion.
- exp_10 / H14 / B13: classifier-head BatchNorm1d momentum 0.1 -> 0.01 only. Smoke val_acc=4.32 (pass). Probe `1230-174424`, branch20+5, seeds 0,1: mean Δval=-0.65 (seeds +0.22/-1.51), Δgap=-0.14, within old floor ±0.95; both B13 seeds failed threshold 1.34. H14 inconclusive; no full confirm and no promotion.
- exp_11 / H15 / B14: final MaxViT stage width 128 -> 256 only. Smoke val_acc=4.19 (pass). Probe `1230-183623` crashed in both seeds: architecture mismatch with master ckpt_ep20.pt; the harness requires `--from 0` for architecture changes. No Δ, no B14 result, no full confirm; H15 inconclusive and B14 open. No promotion.
- exp_11 corrected from-scratch / H16 / B15: same width change, probe `1230-193840`, epoch0+5, seeds 0,1: mean Δval=-0.41 within reported floor ±1.98, Δgap=+0.10; seed deltas +0.57/-1.39. B15 inconclusive (posterior 0.442); H16 inconclusive; no full confirm and no promotion.
- exp_12 / H17 / B16: OneCycle PCT_START 0.3 -> 0.6 only. Smoke val_acc=3.88 (pass). Probe `1230-210814`, branch20+5, seeds 0,1: mean Δval=-3.70 (seeds -2.22/-5.17), Δgap=-1.04; worse beyond reported two-seed floor ±1.36. H17 refuted; B16 inconclusive (posterior 0.384); no full confirm and no promotion. Actual branch analysis shows lower attention entropy and weak MLP residual branches.
- exp_13 / H18 / B17: MLP_RATIO 4 -> 8 only, from scratch. Smoke val_acc=4.89 (pass). Probe `1230-215414`, epoch0+5, seeds 0,1: mean Δval=+0.21 (seeds +0.94/-0.51), Δgap=+0.09, within reported two-seed floor ±1.36; both B17 seeds failed the registered 2.80 threshold. H18 inconclusive; B17 inconclusive (posterior 0.429); no full confirm and no promotion.

## Current bottleneck
- Master remains unchanged at 66.9%. The late curve is still rising and the train-val gap is 11.31 pts.
- Global/permanent/windowed late LR reductions, delayed Peak PCT_START, head-BN momentum reduction, final-stage width, and MLP-capacity increase have not produced a promotable full-run improvement; do not repeat those probes.
- No mechanism has been promoted. Frontier H-variance remains only a decision hint; the winning augmentation/weight-decay cell is policy-frozen for ordinary probes.

## Next experiments (ranked; top = next run)
1. Next round: do not rerun exp_11, exp_12, or exp_13. Use a fresh measurement to choose any new branch-compatible intervention; architecture changes require `--from 0` and a new registered hypothesis/belief. If no measurement-supported idea remains, record STOP and the open questions.
2. A frontier winner requires operator unfreezing plus the normal probe -> confirm -> promote path. Do not probe frozen frontier knobs through `--set`.
