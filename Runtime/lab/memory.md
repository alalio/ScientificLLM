# Experiment log (append-only)

- Round 2 diagnostic frameworks (master `539fc780b93b`): errors measured top-k/NCM/ceiling; curves measured budget and data axes; frontier measured augmentation×wd cells. B2 and B3 became ESTABLISHED; B1 stayed inconclusive. Frontier H-variance remains a hint, not a promoted mechanism.
- exp_1 / H5 / B4 — question: does MBConv BN momentum 0.1 improve branch validation? Prediction: paired gain beyond floor. Result: probe mean +1.11 (floor/sqrt2 0.95), but B4 seed1 failed and full confirm Δ=-0.2. Conclusion: H5 refuted at full-run level; no promotion.
- exp_2 / H6 / B5 — question: does FINAL_DIV_FACTOR=100 improve late-schedule validation? Prediction: paired gain beyond floor. Result: smoke passed; probe mean +0.46 within floor ±0.95; B5 both seeds failed the registered threshold. Conclusion: H6 inconclusive; no full confirm and no promotion.
- exp_3 / H7 / B6 — question: does feature-dimension attention scaling improve branch validation? Prediction: paired gain beyond floor. Result: smoke passed; probe mean +0.27 within floor ±0.95 (seed last3 deltas +0.82/-0.29); B6 both seeds failed the registered threshold. Conclusion: H7 inconclusive; no full confirm and no promotion.

