# MEMORY_DIGEST (rewritten each session start; ≤300 lines)

## Experiments
No probe/confirm experiments yet (memory.md empty as of round 3, 2026-12-30).
All measurements so far are the three harness analysis frameworks: errors, curve,
frontier. This digest supersedes the round-2 version (which predated frontier).

### Analysis: `lab errors` (framework 3) → agent_state/analysis/errors.json
- Question: where does the error live? is 90% even measurable?
- Result (master state.pt, 5000 imgs): top1 66.82, top3 85.32, top5 91.02,
  top10 95.66. NCM 64.9 (Δ vs head −1.92). CKA ep20→final 0.6742.
  Error concentration: normalised_entropy 0.97 (diffuse, not concentrated).
  Superclass: within-superclass error frac 0.428; top-5 superclasses = 48% of
  mapped errors (people 130, aquatic_mammals 125, trees 90, ...).
  Noise audit: top-loss tail (5%) is 100% wrong at EVERY checkpoint →
  val_ceiling_estimate 100.0 (tail is hard-but-learnable, NOT mislabels).
- Hint: H-data-ceiling "plausible" BUT ceiling ≈ 100 contradicts a sub-90
  ceiling — the tail is not mislabels. Hint WEAK/ambiguous; do not conclude.
- Conclusion: information spread across classes (diffuse errors); NCM ≈ head
  (−1.9) so head is not the bottleneck; features carry the signal. Leans
  H-representation/H-budget, not H-head.

### Analysis: `lab curve` (framework 1) → agent_state/analysis/curves.json
- Question: is 90% reachable with more budget?
- Steps axis (epochs from scratch): power-law fit val=a−b·B^−c, a=518.98,
  budget@90 = 122 ep (3.0× current), slope@ref 0.09, rising@ref True.
  BUT raw curve is FLAT over last ~6 ep (ep35→40: 66.65,66.57,66.60,66.50,
  66.83,66.87) — OneCycle annealed LR to ~0 (final_div 5000 → 2e-7). The
  "rising" verdict is the fit extrapolating past the anneal.
- Data axis (HARNESS_DATA_FRAC): fit asymptote 79.84 < 90, budget@90 = None.
  Verdict: H-ceiling plausible — more data alone caps ~80%, recipe/capacity bind.
- Conclusion: two live, competing readings of the plateau:
  (A) H-budget/schedule — flat tail is an LR-anneal artifact; more effective
      training (gentler tail) would keep rising.
  (B) H-capacity/ceiling — recipe+capacity structurally cap ~80%; extra
      training won't reach 90. NOT separated by the curve alone.

### Analysis: `lab frontier` (framework 2) → agent_state/analysis/frontier.json
- Question: is the gap variance or bias? (aug × wd factorial, 9 cells,
  5-epoch paired probes from ep20; last-3-epoch means)
- Result: grid spans val 55.13–58.16, train_clean 60.63–65.91. Peak
  a0.5_w0.01_s0: val 58.16, train_clean 65.91, gap 7.75. Master cell
  a1.0_w0.1_s0: val 56.77, train_clean 63.81, gap 7.04. Peak − master =
  +1.39 val < floor 1.89 → NOT beyond noise. Pareto front = [peak] only.
  Lower aug + lower wd raises BOTH train_clean and val (Pareto direction,
  not a bias-variance trade) but within noise. wd 0.5 hurts everywhere
  (train_clean drops → bias side).
- Hint: H-knobs-exhausted "plausible": moving knobs only trades coordinates;
  constraint structural. (train_clean DOES vary across the grid, so not pure
  H-bias; but no cell clears the floor.)
- Conclusion: regularisation knobs (frozen for probe --set) are exhausted at
  this resolution. The editable surface (LR schedule, capacity, GRAD_CLIP,
  BN_MOMENTUM) is untested.

## Surviving mechanisms
- master: final_val_acc 66.87, best 66.87@ep40, train-val gap 11.21 pts,
  code 539fc780b93b. 3.74M params. train_clean_acc plateaus ~78%, val ~66.9%.
- Noise: probe floor ±1.89 pts (branch 20, 5 ep, paired rms 0.629 over 6);
  full-run seed Δ 0.42; promotion threshold 0.84; gap may widen ≤ +0.5.
- Controls: 539fc780b93b_f20_e5_s0 (cached master branch-20 control).
  ckpt_ep20.pt and ckpt_ep30.pt exist → probes from 20 or 30 allowed.
- Scheduler is REBUILT from config on resume (load_branch fast-forwards
  last_epoch), so FINAL_DIV_FACTOR / BASE_LEARNING_RATE / PCT_START edits
  DO take effect from a branch point. Architecture changes CANNOT branch
  (ARCH MISMATCH exit) — must probe --from 0 or full confirm.
- Time left this round: ~10.9 h. GPUs 0,1 (DDP). ~32 s/epoch, ~22 min/full run.

## Ruled out
- H-head (info in features, head binds): NCM ≈ head (−1.9), top10 95.7 ≫ top1
  66.8 — head is NOT the binding constraint. (weak, from errors.json)
- H-data-ceiling as "tail is mislabels": tail is hard-but-learnable (ceiling
  ~100). (from errors.json)
- Regularisation knobs as a fix: frontier peak beats master cell by only
  +1.39 < floor 1.89; wd 0.5 hurts train_clean everywhere. (from frontier.json)

## Open questions / next
- Separate H-budget (schedule artifact) from H-capacity (structural ~80% cap)
  with a probe in the TAIL window: branch ep30, 10 epochs (ep31–40), edit
  FINAL_DIV_FACTOR 5000→50 (tail LR ~100× higher). Δ > floor → schedule
  binds; |Δ| ≤ floor → converged/capacity binds; Δ < −floor → annealing
  itself is load-bearing (a third story).
- Editable surface (NOT frozen): BASE_LEARNING_RATE, PCT_START, DIV_FACTOR,
  FINAL_DIV_FACTOR, GRAD_CLIP, STEM/BLOCK_CHANNELS, BLOCK_LAYERS, STRIDES,
  PARTITION_SIZES, HEAD_DIM, SQUEEZE/EXPANSION/MLP_RATIO, BN_MOMENTUM,
  ATTN_SCALE_BY_HEAD_DIM. Frozen: data, EPOCHS, WEIGHT_DECAY, JITTER, MIXUP_*,
  CUTMIX_ALPHA, LABEL_SMOOTHING, STOCHASTIC_DEPTH, MLP/ATTENTION_DROPOUT,
  DECAY_NORM_WEIGHTS.