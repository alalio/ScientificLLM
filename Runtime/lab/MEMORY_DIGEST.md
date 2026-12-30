# Memory digest

## Diagnostic frameworks (master `539fc780b93b`)
- **Question:** where does the error live, and are 90% reachable with more budget or data, or are regularization knobs binding?
- **Prediction/result:** errors measured top-k/NCM/ceiling; curves measured step and data axes; frontier measured augmentation × weight-decay cells.
- **Result:** B2 and B3 became ESTABLISHED for their diagnostic settings; B1 stayed inconclusive. Frontier H-variance remains a hint, not a promoted mechanism.
- **Conclusion:** budget scaling is diagnostic evidence only; the data-axis asymptote is 79.905 for that measurement. No frontier cell was promoted.

## exp_1 / H5 / B4 — MBConv BN momentum 0.1
- **Question:** does MBConv BN momentum 0.1 improve branch validation?
- **Prediction:** paired gain beyond the noise floor.
- **Result:** probe mean +1.11 (two-seed floor/sqrt2 0.95), but seed 1 failed; full confirm Δ=-0.2.
- **Conclusion:** H5 refuted at full-run level; no promotion.

## exp_2 / H6 / B5 — FINAL_DIV_FACTOR=100
- **Question:** does a higher OneCycle final LR improve late-schedule validation?
- **Prediction:** paired gain beyond the noise floor.
- **Result:** smoke passed; probe mean +0.46 within floor ±0.95; both B5 seeds failed.
- **Conclusion:** H6 inconclusive; no full confirm and no promotion.

## exp_3 / H7 / B6 — feature-dimension attention scaling
- **Question:** does feature-dimension attention scaling improve branch validation?
- **Prediction:** paired gain beyond the noise floor.
- **Result:** smoke passed; probe mean +0.27 within floor ±0.95 (seed deltas +0.82/-0.29); both B6 seeds failed.
- **Conclusion:** H7 inconclusive; no full confirm and no promotion.

## exp_4 / H8 / B7 — lower peak LR to 5e-4
- **Question:** does lower peak LR reduce memorisation?
- **Prediction:** paired branch gain beyond the noise floor.
- **Result:** probe mean +3.04 (seeds +2.91/+3.17), Δgap +0.11; B7 ESTABLISHED at branch level. Full runs were killed incomplete at ep20/ep25 with final 48.15/54.87.
- **Conclusion:** H8 refuted at full-run level; no promotion. Branch result is not a full-run fact.

## exp_5 / H9 / B8 — late-only 0.5 LR scaling after ep20
- **Question:** does late-only 0.5 LR scaling help?
- **Prediction:** paired branch gain beyond the noise floor.
- **Result:** probe mean +2.98 (seeds +2.81/+3.15), Δgap +0.14; B8 ESTABLISHED at branch level. Full seed 0 was killed incomplete at ep36 with final 65.05.
- **Conclusion:** branch mechanism only; no promotion.

## exp_6 / H10 / B9 — delayed 0.5 LR scaling to ep30
- **Question:** does delaying 0.5 LR scaling to ep30 help?
- **Prediction:** paired branch gain beyond the noise floor.
- **Result:** probe mean +0.21 within floor ±0.95 (seeds +0.333/+0.09); B9 inconclusive.
- **Conclusion:** no full confirm and no promotion.

## exp_7 / H11 / B10 — milder late-only 0.8 LR scaling after ep20
- **Question:** does a milder permanent late scale help?
- **Prediction:** paired branch gain beyond the noise floor without widening the gap.
- **Result:** smoke passed; probe mean +1.06 (seeds +1.11/+1.00), Δgap +0.32. The two-seed mean exceeds floor/sqrt2 0.95, but both per-seed B10 thresholds failed; B10 inconclusive. Full seed 0 completed at 66.51 vs master 66.9 (Δ=-0.39), gap 10.74 (Δgap=-0.56), test 65.97.
- **Conclusion:** H11 inconclusive; no promotion. The full curve gained around ep22-29 but fell below master after about ep30.

## exp_8 / H12 / B11 — transient 0.8 LR scale during epochs 21-23
- **Question:** does a short scale window followed by master LR from epoch 24 help?
- **Prediction:** paired branch20+5 gain beyond the one-seed noise floor without widening the gap.
- **Result:** scheduler boundary check passed; smoke passed at 4.57. Probe `1230-155006`: mean +0.45 (seeds +0.51/+0.39), Δgap +0.01, within floor ±0.95. Epochs 24/25 were negative. Both B11 seeds failed the registered threshold; B11 inconclusive.
- **Conclusion:** H12 inconclusive; no full confirm and no promotion.

## exp_9 / H13 / B12 — windowed 0.8 LR scale during epochs 21-30
- **Question:** does a bounded 0.8 scale window, followed by master LR after epoch 30, improve the branch interval?
- **Prediction:** paired branch20+10 gain beyond the one-seed noise floor without widening the gap.
- **Result:** probe `1230-164016`: mean +0.37 (seeds +0.18/+0.56), Δgap -0.08, within floor ±0.95. Both B12 seeds failed the registered threshold 1.34; B12 inconclusive.
- **Conclusion:** H13 inconclusive; no full confirm and no promotion.

## exp_10 / H14 / B13 — classifier-head BatchNorm1d momentum 0.1 -> 0.01
- **Question:** does changing only the classifier-head BN momentum improve branch20+5 validation?
- **Prediction:** paired gain beyond the one-seed noise floor without widening the gap.
- **Result:** smoke passed at 4.32. Probe `1230-174424`: mean -0.65 (seeds +0.22/-1.51), Δgap -0.14, within floor ±0.95; both B13 seeds failed threshold 1.34. H14 marked inconclusive.
- **Conclusion:** no full confirm and no promotion; the predicted positive direction was wrong.

## Round 9 measurement
- **Question:** do per-class calibration and head-BN statistics support another head intervention?
- **Result:** master class-gap mean=11.36 pts (std=8.71), head row-norm/class-accuracy correlation=0.745; exp_10 branch head running-var median≈1.00 at momentum 0.01 versus master 0.5055 at 0.1, with row-norm correlation 0.739/0.687.
- **Conclusion:** no support for another head-only tweak; errors remain concentrated in visually similar classes.

## exp_11 / H15 / B14 — final MaxViT stage width 128 -> 256
- **Question:** does increasing only final-stage capacity improve validation?
- **Prediction:** paired gain beyond the one-seed noise floor without widening the gap.
- **Result:** smoke passed at 4.19. Probe `1230-183623` crashed in both seeds because the architecture no longer matches the epoch-20 checkpoint; no Δ or B14 result.
- **Conclusion:** H15 inconclusive, B14 open; no full confirm and no promotion. Architecture changes require `--from 0` and a new registered from-scratch hypothesis/belief.

## Surviving mechanisms / ruled out
- No mechanism has been promoted; master remains `539fc780b93b` at 66.9% final validation.
- B2/B3 are established only for their diagnostic settings; B7/B8 are established only for branch probes, not full runs.
- H5/H8 full-run improvements are refuted; H6/H7/H9/H10/H11/H12/H13/H14/H15 do not justify promotion. H9/B8 are branch-only evidence.
- Repeated LR-schedule windows, head-BN momentum reduction, and the attempted width branch do not justify promotion; do not duplicate exp_8, exp_9, exp_10, or the crashed exp_11 branch probe.
- Frontier H-variance is only a decision hint; no regularisation mechanism is proven.
- Any architecture-changing follow-up needs a new from-scratch registration; any other new candidate needs a fresh measurement and registered hypothesis/belief.
