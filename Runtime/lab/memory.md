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
- Status: config.py edited (1-line), CPU smoke test passed. LAUNCHED seed 0 this episode.

## exp_1: Input normalization (CIFAR-100 per-channel mean/std)
- Question: Does adding per-channel normalization improve val acc?
- Prediction: +2 to +4 pts over 66.95, by ep 40.
- Result (seed 0, mean last-5): 66.65 vs baseline 66.71 → Δ=-0.06 pts (test 67.30 vs 66.58).
- Conclusion: REFUTED. Per-channel normalization is neutral (within seed noise). H1 dead.

## exp_2: Raise peak LR 1e-3 → 2e-3 (full run, seed 0)
- Prediction: +1 to +3 pts over 66.71 by ep 40.
- Result: final_val 68.70, mean5=68.42. Δval=+1.71, Δgap=+1.69 (gap 10.95→12.64).
- Conclusion: H2 PARTIALLY CONFIRMED — higher LR works (+1.71 val) but overfits badly (gap +1.69). Fails promotion rule (Δgap must be ≤+0.5). Need to reduce overfitting to combine LR gain with acceptable gap.

## exp_3: LR 2e-3 + PCT_START 0.5 (longer warmup to reduce overfitting) [PRE-REGISTERED]
- Question: Can extending warmup from 30%→50% of epochs reduce the overfitting gap from +1.69 to ≤+0.5 while retaining the +1.7 val gain?
- Rationale: exp_2 reached peak LR at ep 12 (30% of 40); with PCT_START=0.5, peak is at ep 20, leaving only 20 epochs at high LR instead of 28. This should reduce overfitting.
- Prediction: Δval +1.0 to +1.7, Δgap ≤+0.5 (promotion-eligible).
