# Memory digest — memory.md compressed at session start

Compressed 2027-01-02 (Round 2 end). Master: CIFAR-100 MaxViT, 66.9% val
(seed 0), gap 11.31, code 539fc780b93b. Probe floor ±1.81; promotion needs
CI-excluding-0 EWMA Δval AND mean Δgap ≤ +0.5.

## Measurement frameworks (Round 1)
- `lab errors`: top1 66.86 / top5 90.78 / top10 95.7; NCM 65.12 ≈ head
  (Fisher 0.61) → features bind, not head. 42.7% of mapped errors
  within-superclass. Naive ceiling 71.88 (28.1% never learned) — later shown
  recipe-dependent (exp_1 ceiling 76.28).
- `lab curve`: still rising at ep40 (0.10 pt/ep), steps fit degenerate
  (asymptote 522); data asymptote 79.9 < 90 → 90% unreachable in this family.
- `lab frontier`: train_clean caps 60-66 across aug×wd grid, val tracks
  train_clean → gap is fitting/bias, not variance; knobs exhausted.

## Experiments (question → prediction → result → conclusion)
1. **exp_1 mixup-off clean phase after ep20** (H1/B1, from F1/F3/F10).
   Predict: val up, gap widens modestly. Probe ΔEWMA +2.26/+4.04, CI excl 0,
   Δgap +4.08. Confirm 69.09/69.40 (Δ +2.34/+2.58), gap ~24.1.
   → **B1 ESTABLISHED** (post 0.991). Mechanism M1: soft targets blunt
   within-superclass margins. Promotion blocked by gap rule.
2. **exp_1 dose: clean only ep24-25** (H2/B2). Predict disproportionate gain.
   EWMA +0.42/+1.96, CI straddles 0. → Gain scales with dose, not late-only.
3. **exp_2 mixup-alpha decay ep20→40, floor 0.25×** (H3/B3). Probe +0.43
   (mild window only). Confirm 67.86/68.25 (Δ +1.00/+1.43), Δgap +0.48.
   → B3 inconclusive (0.914) but gap-safe; best promotable candidate.
   Promotion REFUSED: no matched master seed-1 run (harness issue filed).
4. **exp_3 capacity [64,128,192,256]×[2,3,3,2]** (H4/B4). Predict val up.
   Both seeds early-killed ep22-23, ΔEWMA −4.08/−4.83, underfits.
   → Refuted: capacity underfits under frozen 40-epoch recipe.
5. **exp_4 pct_start 0.1** (H5/B5). Predict faster fit. Probe Δ −0.41,
   worse early val_loss. → Refuted: no warmup waste.
6. **exp_5 BN_MOMENTUM 0.1** (H6/B6). Probe +1.36/+0.62, smoke 9.34% @2ep.
   Confirm 66.69/67.22 (Δ −0.21/+0.32). → Probe inverted; transient only.
7. **exp_6 ATTN_SCALE_BY_HEAD_DIM False** (H7/B7). Probe +0.37/−0.11. → Null.
8. **exp_7 PARTITION_SIZES [4,4,4,4]** (H8/B8). Seed 0 Δ −0.32, seed 1
   early-killed ep27. → Refuted: finer windows don't help.
9. **exp_8 alpha-decay floor 0.1×** (H9/B9). Confirm 68.34/68.44
   (Δ +1.44/+1.54), mean Δgap +0.53. → Dose-response confirmed
   (0.25× → +1.16, 0.1× → +1.49, full clean → +2.34); gap cost at deep dose.

## Surviving mechanisms
- M1 (ESTABLISHED, B1): soft Mixup/CutMix targets blunt within-superclass
  margins in the decay phase; clean targets sharpen rank-1 decisions.
- M2 (inconclusive, B3): partial softening via alpha decay retains ~half the
  gain with no gap cost; benefit is dose-dependent.

## Ruled out
Capacity widen/deepen; pct_start 0.1; BN_MOMENTUM 0.1; attention scale False;
partition 4; aug×wd regularisation knobs.

## Open questions
- Q4: stacking alpha-decay with a second orthogonal lever (no positive
  second lever remains; likely closable).
- Q2/Q3 resolved: never-learned tail partly under-training (exp_1 learned
  4.4 pts master never learned); gap is fitting/bias, not variance.
- Promotion of exp_2 blocked on harness: no path to matched master seed ≥1.
