# Memory digest

## Round 2 diagnostic frameworks (master `539fc780b93b`)
- **Question:** measure error structure/data ceiling, budget scaling, and augmentation × weight-decay frontier.
- **Prediction/result:** errors measured top-k/NCM/ceiling; curves measured budget and data axes; frontier measured augmentation × weight-decay cells.
- **Beliefs:** B2 and B3 became ESTABLISHED; B1 stayed inconclusive.
- **Conclusion:** frontier H-variance remains a hint, not a promoted mechanism.

## exp_1 / H5 / B4 — MBConv BN momentum 0.1
- **Question:** does MBConv BN momentum 0.1 improve branch validation?
- **Prediction:** paired gain beyond the noise floor.
- **Result:** probe mean +1.11 (floor/sqrt2 0.95), but B4 seed 1 failed; full confirm Δ = -0.2.
- **Conclusion:** H5 refuted at full-run level; no promotion.

## exp_2 / H6 / B5 — FINAL_DIV_FACTOR=100
- **Question:** does FINAL_DIV_FACTOR=100 improve late-schedule validation?
- **Prediction:** paired gain beyond the noise floor.
- **Result:** smoke passed; probe mean +0.46 within floor ±0.95; B5 both seeds failed the registered threshold.
- **Conclusion:** H6 inconclusive; no full confirm and no promotion.

## exp_3 / H7 / B6 — feature-dimension attention scaling
- **Question:** does feature-dimension attention scaling improve branch validation?
- **Prediction:** paired gain beyond the noise floor.
- **Result:** smoke passed; probe mean +0.27 within floor ±0.95 (seed last3 deltas +0.82/-0.29); B6 both seeds failed the registered threshold.
- **Conclusion:** H7 inconclusive; no full confirm and no promotion.

## exp_4 / H8 / B7 — lower peak LR to 5e-4
- **Question:** does lower peak LR reduce memorisation?
- **Prediction:** paired branch gain beyond the noise floor.
- **Result:** probe mean +3.04 (seeds +2.91/+3.17), Δgap +0.11; B7 ESTABLISHED at branch level. Full runs were killed incomplete at ep20/ep25 with final 48.15/54.87.
- **Conclusion:** H8 refuted at full-run level; no promotion.

## exp_5 / H9 / B8 — late-only 0.5 LR scaling after ep20
- **Question:** does late-only 0.5 LR scaling help?
- **Prediction:** paired branch gain beyond the noise floor.
- **Result:** probe mean +2.98 (seeds +2.81/+3.15), Δgap +0.14; B8 ESTABLISHED at branch level. Full seed0 was killed incomplete at ep36 with final 65.05.
- **Conclusion:** branch mechanism only; no promotion.

## exp_6 / H10 / B9 — delayed 0.5 LR scaling from ep30
- **Question:** does delaying the scale to ep30 help?
- **Prediction:** paired branch gain beyond the noise floor.
- **Result:** probe mean +0.21 within floor ±0.95 (seeds +0.333/+0.09); B9 inconclusive.
- **Conclusion:** no full confirm and no promotion.

## exp_7 / H11 / B10 — milder late-only 0.8 LR scaling after ep20
- **Question:** does a milder permanent late scale help?
- **Prediction:** paired branch gain beyond the noise floor without widening the gap.
- **Result:** smoke passed; probe mean +1.06 (seeds +1.11/+1.00), Δgap +0.32. The two-seed mean exceeds floor/sqrt2 0.95, but both per-seed B10 thresholds failed; B10 inconclusive. Full seed0 completed at 66.51 vs master 66.9 (Δ=-0.39), gap 10.74 (Δgap=-0.56), test 65.97.
- **Conclusion:** H11 inconclusive; no promotion. Full curve gained around ep22-29 but fell below master after about ep30.

## exp_8 / H12 / B11 — transient 0.8 LR scale during epochs 21-23
- **Question:** does a short scale window followed by master LR from epoch 24 help?
- **Prediction:** paired branch20+5 gain beyond the one-seed noise floor without widening the gap.
- **Result:** scheduler boundary check passed; smoke passed at 4.57. Probe `1230-155006`: mean +0.45 (seeds +0.51/+0.39), Δgap +0.01, within floor ±0.95; epochs 24/25 were negative. Both B11 seeds failed the registered threshold, so B11 inconclusive.
- **Conclusion:** H12 inconclusive; no full confirm and no promotion.

## Surviving mechanisms / ruled out
- No mechanism has been promoted; master remains `539fc780b93b` at 66.9% final validation.
- B2/B3 are established only for their diagnostic settings; B7/B8 are established only for branch probes, not full runs.
- H5/H8 full-run improvements are refuted; H6/H7/H9/H10/H11/H12 do not justify promotion. H9/B8 are branch-only evidence.
- Frontier H-variance is only a decision hint; no regularisation mechanism is proven.
- Next unregistered idea: register H13/B12 for a 0.8 scale window during ep21-30 followed by master LR, using a branch20+10 probe so the probe actually covers the window; branch20+5 would duplicate exp_7 over the tested interval.
