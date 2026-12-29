# Memory digest

`memory.md` was read in full for this fresh session. Master reference: `539fc780b93b`.

## Experiments

- **Round 2 diagnostic frameworks** — Question: where does the gap live across error structure, learning-curve budget, and regularization? Prediction: errors/curves/frontier would separate head, representation, data-ceiling, budget, and variance explanations. Result: `errors`, `curves`, and `frontier` were measured; B2 and B3 became ESTABLISHED, while B1 remained inconclusive. Conclusion: the frontier's H-variance remains a hint, not an established or promoted mechanism.
- **exp_1 / H5 / B4 — MBConv BN momentum 0.1** — Question: does MBConv batch-normalization momentum 0.1 improve branch validation? Prediction: a paired gain beyond the noise floor. Result: probe mean +1.11 with floor/sqrt(2) 0.95, but B4 failed on seed 1 and full confirmation gave Δ=-0.2. Conclusion: H5 refuted at full-run level; no promotion.
- **exp_2 / H6 / B5 — FINAL_DIV_FACTOR=100** — Question: does `FINAL_DIV_FACTOR=100` improve late-schedule validation? Prediction: a paired gain beyond the noise floor. Result: smoke passed; probe mean +0.46 within floor ±0.95, and B5 failed the registered threshold on both seeds. Conclusion: H6 inconclusive; no full confirmation and no promotion.
- **exp_3 / H7 / B6 — feature-dimension attention scaling** — Question: does feature-dimension attention scaling improve branch validation? Prediction: a paired gain beyond the noise floor. Result: smoke passed; probe mean +0.27 within floor ±0.95 (last-three deltas +0.82/-0.29), and B6 failed the registered threshold on both seeds. Conclusion: H7 inconclusive; no full confirmation and no promotion.

## Surviving mechanisms

- B2 and B3 are ESTABLISHED; consult `belief.py show`, `facts.md`, and the ledger for their exact claims and code/settings before reuse.
- B1 is inconclusive, not a fact.
- Frontier H-variance is only a measurement hint; it has not been promoted.

## Ruled out

- H5/B4 (MBConv BN momentum 0.1): refuted at full-run level on the recorded master; do not repeat as an unprobed tuning run.
- H6/B5 (`FINAL_DIV_FACTOR=100`) and H7/B6 (feature-dimension attention scaling): inconclusive at probe level; no promotion, and their registered thresholds failed on both seeds.

## Next step

- Read `facts.md`, `NEXT.md`, `lab status`, and `python3 belief.py show`; reuse existing measurements and avoid duplicating an unprobed experiment.
