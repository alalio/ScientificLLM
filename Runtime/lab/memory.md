# Experiment log (append-only)

## exp_1: Input normalization (CIFAR-100 per-channel mean/std)
- Question: Does adding per-channel normalization (x/255 - mean)/std to to_input() improve val acc?
- Prediction: +2 to +4 pts over 66.95, by ep 40.
- Result (seed 0, mean last-5): 66.65 vs baseline 66.71 → Δ=-0.06 pts (test 67.30 vs 66.58).
- Conclusion: REFUTED. Per-channel normalization is neutral (within seed noise). H1 dead.

## exp_2: Raise peak LR 1e-3 → 2e-3  [PRE-REGISTERED]
- Question: Is the model undertraining? Does a 2x higher OneCycleLR peak reach a better min by ep40?
- Evidence: val still rising at ep40 (66.59→66.87→66.95); 3.7M ViT likely wants higher LR.
- Prediction: +1 to +3 pts over baseline mean5 (66.71), by ep 40.
- Status: config.py edited (1-line), CPU smoke test passed. Launch-ready, not yet launched.

## exp_1: Input normalization (CIFAR-100 per-channel mean/std)
- Question: Does adding per-channel normalization improve val acc?
- Prediction: +2 to +4 pts over 66.95, by ep 40.
- Result (seed 0, mean last-5): 66.65 vs baseline 66.71 → Δ=-0.06 pts (test 67.30 vs 66.58).
- Conclusion: REFUTED. Per-channel normalization is neutral (within seed noise). H1 dead.
