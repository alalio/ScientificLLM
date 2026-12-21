# Experiment log (append-only)

## exp_1: Input normalization (CIFAR-100 per-channel mean/std)
- Question: Does adding per-channel normalization (x/255 - mean)/std to to_input() improve val acc?
- Prediction: +2 to +4 pts over 66.95, by ep 40.
- Status: CREATED, data.py edit pending, NOT launched.
