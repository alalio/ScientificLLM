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

## Surviving mechanisms / ruled out
- No mechanism has been promoted from these experiments.
- H5 full-run improvement is refuted; H6 and H7 are inconclusive, not established.
- B2/B3 are established on the measured settings; B1 remains inconclusive.
- Frontier H-variance is only a decision hint; no regularisation mechanism is proven.
