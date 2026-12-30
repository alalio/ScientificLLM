# Experiment log (append-only)

## Round 1 (master 539fc780b93b, 66.88)
- MEASURE errors (fixed script): top1 66.82/top10 95.54; NCM 65.28 ≈ head
  66.82 → head not bottleneck; errors diffuse, 43% within-superclass;
  CKA ep20→final 0.68. Noise-audit hint degenerate.
- MEASURE curve: steps fit degenerate (asymptote 520); slope +0.127/ep at
  ep40, rising. Data axis asymptote 80.16 (3 pts, c fixed) — both weak.
- MEASURE frontier (aug 0.5–2.0 × wd 0.01–0.5): peak Δ +0.96, within floor.
  Low-aug extension (aug 0.125–0.25): peak MIXUP 0.1/CUTMIX 0.125/JITTER
  0.025/WD 0.001 → +2.25 (s0), +2.74 (s1) vs master cell. B1 ESTABLISHED
  (0.985). aug=0 cells crash (timm assert). Knobs frozen → unpromotable.

## Round 2
- exp_1: BASE_LEARNING_RATE 1e-3→2e-3, probe ep20+5, seeds 0,1.
  Prediction: >+1.51. Result: Δval −5.27 / −4.29, mean −4.78. WRONG.
  H3 refuted, H4 confirmed (low-aug gain is mixup-specific). B3 inconclusive
  (posterior 0.20, 2 fails).
- exp_2: BN_MOMENTUM 0.01→0.1, probe ep20+5, seeds 0,1.
  Prediction: >+1.51. Result: +1.24 / +0.60, mean +0.92 — within 2-seed
  floor ±1.07. H5 inconclusive, H6 confirmed. B4 inconclusive (0.20).
- exp_3: BLOCK_LAYERS [2,3,2,1]→[3,4,3,2], confirm seeds 0,1.
  Prediction: >+0.78. Result: 68.45 (Δ+1.57, gap +0.65) / 68.80 (Δ+1.92,
  gap +0.21); mean Δ +1.75, mean Δgap +0.43. B5 ESTABLISHED (0.985).
  PROMOTED → master 70824a4bc4bc. Promotion lost checkpoints → branch
  probes blocked (precheck: no ckpt_ep20.pt in master/run).
