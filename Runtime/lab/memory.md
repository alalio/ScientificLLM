# Experiment log (append-only)

## exp_1: Input normalization (CIFAR-100 per-channel mean/std)
- Question: Does adding per-channel normalization (x/255 - mean)/std to to_input() improve val acc?
- Prediction: +2 to +4 pts over 66.95, by ep 40.
- Result (seed 0, mean last-5): 66.65 vs baseline 66.71 → Δ=-0.06 pts (test 67.30 vs 66.58).
- Conclusion: REFUTED. Per-channel normalization is neutral (within seed noise). H1 dead.

## exp_2: Raise peak LR 1e-3 → 2e-3 (full run, seed 0)
- Prediction: +1 to +3 pts over 66.71 by ep 40.
- Result: final_val 68.70, mean5=68.42. Δval=+1.71, Δgap=+1.69 (gap 10.95→12.64).
- Conclusion: H2 PARTIALLY CONFIRMED — higher LR works (+1.71 val) but overfits badly (gap +1.69). Fails promotion rule (Δgap must be ≤+0.5). Need to reduce overfitting to combine LR gain with acceptable gap.

## exp_3: LR 2e-3 + PCT_START 0.5 (killed twice, DROPPED)
- Prediction: Δval +1.0 to +1.7, Δgap ≤+0.5.
- Result: killed at ep20 both times (final 41.64, 39.74). No valid data.
- Conclusion: DROPPED. Harness killed both attempts. Moving to PCT_START=0.6 (exp_4).

## exp_4: LR 2e-3 + PCT_START 0.6 (launching now)
- Question: Does PCT_START=0.6 (peak at ep24, only 16 epochs at high LR) reduce overfitting gap to ≤+0.5 while retaining ≥+0.5 val gain?
- Prediction: Δval +0.5 to +1.5, Δgap ≤+0.5 (promotion-eligible).
- Status: LAUNCHED seed 0.
